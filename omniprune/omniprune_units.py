import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

def omniprune(
    input_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    audio_token_id: int,
    video_token_id: int,
    num_input_frames: int,
    keep_ratio: Optional[float],
    audio_attn_scores: Optional[torch.Tensor],
    video_attn_scores: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:

    device = input_embeds.device
    is_batched = input_embeds.dim() == 3
    if is_batched:
        B, L, D = input_embeds.shape
        flat_embeds = input_embeds.reshape(-1, D)
        flat_ids = input_ids.reshape(-1)
    else:
        L, D = input_embeds.shape
        flat_embeds = input_embeds
        flat_ids = input_ids

    video_indices = torch.nonzero(flat_ids == video_token_id, as_tuple=True)[0]
    audio_indices = torch.nonzero(flat_ids == audio_token_id, as_tuple=True)[0]
    text_indices_all = torch.nonzero(
        (flat_ids != video_token_id) & (flat_ids != audio_token_id),
        as_tuple=True,
    )[0]

    if video_indices.numel() == 0 and audio_indices.numel() == 0:
        global_mask = torch.ones(flat_embeds.size(0), dtype=torch.bool, device=device)
        return (input_embeds if is_batched else flat_embeds), global_mask

    video_feature = flat_embeds[video_indices]
    audio_feature = flat_embeds[audio_indices]
    if video_indices.numel() > 0 or audio_indices.numel() > 0:
        last_mm_idx = -1
        if video_indices.numel() > 0:
            last_mm_idx = max(last_mm_idx, int(video_indices.max().item()))
        if audio_indices.numel() > 0:
            last_mm_idx = max(last_mm_idx, int(audio_indices.max().item()))
        text_indices = text_indices_all[text_indices_all > last_mm_idx]
        if text_indices.numel() == 0:
            text_indices = text_indices_all
    else:
        text_indices = text_indices_all

    text_feature = flat_embeds[text_indices]

    video_keep = torch.zeros(video_feature.size(0), dtype=torch.bool, device=device)
    audio_keep = torch.zeros(audio_feature.size(0), dtype=torch.bool, device=device)

    num_frames = max(int(num_input_frames), 1) if num_input_frames is not None else 1
    # Minimum window length (in frames) for the audio-anchor partitioner.
    min_window_frames = 2

    v_len = video_feature.size(0)
    a_len = audio_feature.size(0)

    def _slice_scores(
        scores: Optional[torch.Tensor], start: int, end: int, count: int
    ) -> torch.Tensor:
        if scores is None:
            return torch.zeros(count, device=device)
        if not isinstance(scores, torch.Tensor):
            scores = torch.tensor(scores, device=device)
        s = scores[start:end]
        s = s.reshape(-1).to(device=device, dtype=torch.float32)
        if s.numel() < count:
            pad = torch.zeros(count - s.numel(), device=device, dtype=s.dtype)
            s = torch.cat([s, pad], dim=0)
        elif s.numel() > count:
            s = s[:count]
        return s

    def _fixed_bounds(seq_len: int, windows: int) -> List[int]:
        return torch.linspace(0, seq_len, steps=windows + 1).round().long().tolist()

    def _frame_to_token_bounds(frame_bounds: List[int], seq_len: int) -> List[int]:
        if not frame_bounds:
            return [0, seq_len]
        bounds = []
        for frame_idx in frame_bounds:
            token_idx = int(round(frame_idx * seq_len / max(num_frames, 1)))
            token_idx = max(0, min(token_idx, seq_len))
            bounds.append(token_idx)
        bounds[0] = 0
        bounds[-1] = seq_len
        return bounds

    def _build_audio_anchor_frame_bounds() -> Optional[List[int]]:
        if num_frames <= 1:
            return None
        if audio_attn_scores is None or a_len == 0:
            return None

        # Per-frame mean audio attention energy.
        audio_scores = _slice_scores(audio_attn_scores, 0, a_len, a_len)
        frame_token_bounds = _fixed_bounds(a_len, num_frames)
        audio_per_frame = []
        for f in range(num_frames):
            start = frame_token_bounds[f]
            end = frame_token_bounds[f + 1]
            if end > start:
                audio_per_frame.append(audio_scores[start:end].mean())
            else:
                audio_per_frame.append(audio_scores.new_tensor(0.0))
        audio_signal = torch.stack(audio_per_frame).float()

        # Smooth to suppress single-frame spikes.
        smoothed = F.avg_pool1d(
            audio_signal.view(1, 1, -1), kernel_size=3, stride=1, padding=1
        ).view(-1)

        # Local maxima of the smoothed audio signal.
        candidate_peaks: List[int] = []
        for idx in range(1, num_frames - 1):
            if (
                smoothed[idx] >= smoothed[idx - 1]
                and smoothed[idx] >= smoothed[idx + 1]
            ):
                candidate_peaks.append(idx)

        bounds = [0]
        last = 0
        for peak in candidate_peaks:
            if peak - last < min_window_frames:
                continue
            bounds.append(peak)
            last = peak

        if bounds[-1] != num_frames:
            bounds.append(num_frames)

        dedup_bounds = [bounds[0]]
        for bound in bounds[1:]:
            if bound > dedup_bounds[-1]:
                dedup_bounds.append(bound)
        return dedup_bounds if len(dedup_bounds) >= 2 else None

    frame_bounds = _build_audio_anchor_frame_bounds()

    if frame_bounds is None:
        num_windows = max(1, int(math.ceil(num_frames / 4)))
        frame_bounds = _fixed_bounds(num_frames, num_windows)
        v_bounds = _fixed_bounds(v_len, num_windows)
        a_bounds = _fixed_bounds(a_len, num_windows)
    else:
        num_windows = len(frame_bounds) - 1
        v_bounds = _frame_to_token_bounds(frame_bounds, v_len)
        a_bounds = _frame_to_token_bounds(frame_bounds, a_len)

    def _farthest_first_indices(x: torch.Tensor, k: int) -> torch.Tensor:
        n = x.size(0)
        if k <= 0 or n == 0:
            return torch.zeros(0, dtype=torch.long, device=x.device)
        k = min(k, n)
        x_norm = x.float()
        x_norm = x_norm / (x_norm.norm(dim=-1, keepdim=True) + 1e-6)
        first = torch.argmax((x_norm * x_norm).sum(dim=1))
        selected = [first]
        min_dist = 1.0 - (x_norm @ x_norm[first].unsqueeze(-1)).squeeze(-1)
        for _ in range(1, k):
            for idx in selected:
                min_dist[idx] = -1.0
            idx = torch.argmax(min_dist)
            selected.append(idx)
            dist_new = 1.0 - (x_norm @ x_norm[idx].unsqueeze(-1)).squeeze(-1)
            min_dist = torch.minimum(min_dist, dist_new)
        return torch.stack(selected)

    def _kmedoids_merge(unselected_feat: torch.Tensor, k: int, iters: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if k <= 0 or unselected_feat.numel() == 0:
            return torch.zeros(0, dtype=torch.long, device=unselected_feat.device), torch.zeros(0, unselected_feat.size(-1), device=unselected_feat.device)
        idx = _farthest_first_indices(unselected_feat, k)
        centers = unselected_feat[idx].float()
        return idx, centers

    def _cluster_merge(unselected_feat: torch.Tensor, k: int, iters: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return _kmedoids_merge(unselected_feat, k, iters)

    keep_quota_ratio = 0.6
    pair_select_thr = 0.6
    total_tokens = v_len + a_len
    if keep_ratio is not None:
        kr = max(0.0, min(float(keep_ratio), 1.0))
        total_budget = int(round(total_tokens * kr))
    else:
        total_budget = total_tokens
    total_budget = min(total_budget, total_tokens)

    v_scores_full = _slice_scores(video_attn_scores, 0, v_len, v_len) if v_len > 0 else None
    a_scores_full = _slice_scores(audio_attn_scores, 0, a_len, a_len) if a_len > 0 else None
    text_norm = (
        F.normalize(text_feature.float(), dim=-1)
        if text_feature.numel() > 0
        else text_feature.new_zeros((0, D), dtype=torch.float32)
    )

    def _normalize_values(values: torch.Tensor) -> torch.Tensor:
        if values.numel() == 0:
            return values
        values = values.float()
        vmax = values.max()
        vmin = values.min()
        if (vmax - vmin).abs().item() < 1e-6:
            return torch.ones_like(values)
        return (values - vmin) / (vmax - vmin + 1e-6)

    fill_pool: List[Tuple[float, str, int]] = []
    occupied_audio = torch.zeros(a_len, dtype=torch.bool, device=device)
    occupied_video = torch.zeros(v_len, dtype=torch.bool, device=device)
    kept_units = 0

    for w in range(num_windows):
        v_start, v_end = v_bounds[w], v_bounds[w + 1]
        a_start, a_end = a_bounds[w], a_bounds[w + 1]

        v_slice = video_feature[v_start:v_end]
        a_slice = audio_feature[a_start:a_end]
        v_count = v_slice.size(0)
        a_count = a_slice.size(0)

        if v_count == 0 and a_count == 0:
            continue

        v_local_scores = (
            v_scores_full[v_start:v_end]
            if v_count > 0
            else flat_embeds.new_zeros((0,), dtype=torch.float32)
        )
        a_local_scores = (
            a_scores_full[a_start:a_end]
            if a_count > 0
            else flat_embeds.new_zeros((0,), dtype=torch.float32)
        )
        # Normalize audio/video saliency independently before merging them into
        # a shared local value vector. This removes cross-modality scale bias
        # while keeping both modalities comparable in [0, 1].
        a_value = _normalize_values(a_local_scores)
        v_value = _normalize_values(v_local_scores)
        local_values = torch.cat([a_value, v_value], dim=0)

        a_norm = (
            F.normalize(a_slice.float(), dim=-1)
            if a_count > 0
            else a_slice.new_zeros((0, D), dtype=torch.float32)
        )
        v_norm = (
            F.normalize(v_slice.float(), dim=-1)
            if v_count > 0
            else v_slice.new_zeros((0, D), dtype=torch.float32)
        )
        av_norm = torch.cat([a_norm, v_norm], dim=0)

        if text_norm.size(0) > 0 and a_count > 0:
            a_text_rel = ((a_norm @ text_norm.t()).max(dim=1).values + 1.0) * 0.5
        else:
            a_text_rel = a_norm.new_zeros((a_count,))
        if text_norm.size(0) > 0 and v_count > 0:
            v_text_rel = ((v_norm @ text_norm.t()).max(dim=1).values + 1.0) * 0.5
        else:
            v_text_rel = v_norm.new_zeros((v_count,))

        if a_count > 0 and v_count > 0:
            av_cross = (a_norm @ v_norm.t()).clamp(-1.0, 1.0)
        else:
            av_cross = None

        all_text_rel = torch.cat([a_text_rel, v_text_rel], dim=0)
        text_thr = max(float(all_text_rel.mean().item()) if all_text_rel.numel() > 0 else 0.0, 0.55)
        value_thr = float(local_values.mean().item()) if local_values.numel() > 0 else 0.5

        def _emit_token_scores(
            count: int,
            values: torch.Tensor,
            text_rel: torch.Tensor,
            offset: int,
            modality: str,
            local_scored_tokens: List[Tuple[float, str, int, int]],
        ) -> None:
            for idx in range(count):
                value_i = float(values[idx].item())
                text_i = float(text_rel[idx].item())
                keep_score = value_i + text_i
                global_idx = offset + idx
                fill_pool.append((keep_score, modality, global_idx))
                if value_i >= value_thr or text_i >= text_thr:
                    local_scored_tokens.append((keep_score, modality, global_idx, idx))

        local_scored_tokens: List[Tuple[float, str, int, int]] = []
        _emit_token_scores(
            a_count,
            a_value,
            a_text_rel,
            a_start,
            "audio",
            local_scored_tokens,
        )
        _emit_token_scores(
            v_count,
            v_value,
            v_text_rel,
            v_start,
            "video",
            local_scored_tokens,
        )
        local_scored_tokens.sort(key=lambda x: x[0], reverse=True)
        local_keep_budget = int(
            round(((float(total_budget) / max(total_tokens, 1)) * keep_quota_ratio) * float(a_count + v_count))
        )
        local_keep_budget = max(0, min(local_keep_budget, len(local_scored_tokens)))

        local_keep_tokens = local_scored_tokens[:local_keep_budget]

        a_protected = torch.zeros(a_count, dtype=torch.bool, device=device)
        v_protected = torch.zeros(v_count, dtype=torch.bool, device=device)
        for keep_score, modality, global_idx, local_idx in local_keep_tokens:
            if kept_units >= total_budget:
                break
            if modality == "audio":
                if occupied_audio[global_idx]:
                    continue
                audio_keep[global_idx] = True
                occupied_audio[global_idx] = True
                a_protected[local_idx] = True
            else:
                if occupied_video[global_idx]:
                    continue
                video_keep[global_idx] = True
                occupied_video[global_idx] = True
                v_protected[local_idx] = True
            kept_units += 1

        if av_cross is not None:
            a_available_idx = torch.nonzero(~a_protected, as_tuple=True)[0]
            v_available_idx = torch.nonzero(~v_protected, as_tuple=True)[0]

            if a_available_idx.numel() > 0 and v_available_idx.numel() > 0:
                used_a = torch.zeros(a_count, dtype=torch.bool, device=device)
                used_v = torch.zeros(v_count, dtype=torch.bool, device=device)
                cross_gate = max(float(((av_cross + 1.0) * 0.5).mean().item()), 0.50)
                pair_gate = max(cross_gate, pair_select_thr)
                local_pair_candidates: List[Tuple[float, int, int]] = []

                for row in range(a_available_idx.numel()):
                    ai = int(a_available_idx[row].item())
                    pair_scores = ((av_cross[ai, v_available_idx] + 1.0) * 0.5)
                    best_pos = int(torch.argmax(pair_scores).item())
                    score = float(pair_scores[best_pos].item())
                    if score < pair_gate:
                        continue
                    vi = int(v_available_idx[best_pos].item())
                    local_pair_candidates.append((score, a_start + ai, v_start + vi))

                for col in range(v_available_idx.numel()):
                    vi = int(v_available_idx[col].item())
                    pair_scores = ((av_cross[a_available_idx, vi] + 1.0) * 0.5)
                    best_pos = int(torch.argmax(pair_scores).item())
                    score = float(pair_scores[best_pos].item())
                    if score < pair_gate:
                        continue
                    ai = int(a_available_idx[best_pos].item())
                    local_pair_candidates.append((score, a_start + ai, v_start + vi))

                local_pair_candidates.sort(key=lambda x: x[0], reverse=True)
                for score, global_a_idx, global_v_idx in local_pair_candidates:
                    ai = global_a_idx - a_start
                    vi = global_v_idx - v_start
                    if used_a[ai] or used_v[vi]:
                        continue
                    used_a[ai] = True
                    used_v[vi] = True
                    if kept_units + 2 > total_budget:
                        continue
                    if occupied_audio[global_a_idx] or occupied_video[global_v_idx]:
                        continue
                    audio_keep[global_a_idx] = True
                    video_keep[global_v_idx] = True
                    occupied_audio[global_a_idx] = True
                    occupied_video[global_v_idx] = True
                    kept_units += 2

    audio_fill_candidates = sorted(
        [candidate for candidate in fill_pool if candidate[1] == "audio"],
        key=lambda x: x[0],
        reverse=True,
    )
    video_fill_candidates = sorted(
        [candidate for candidate in fill_pool if candidate[1] == "video"],
        key=lambda x: x[0],
        reverse=True,
    )

    audio_fill_ptr = 0
    video_fill_ptr = 0

    def _pop_fill_candidate(modality: str) -> Optional[Tuple[float, str, int]]:
        nonlocal audio_fill_ptr, video_fill_ptr
        if modality == "audio":
            while audio_fill_ptr < len(audio_fill_candidates):
                candidate = audio_fill_candidates[audio_fill_ptr]
                audio_fill_ptr += 1
                idx = candidate[2]
                if not occupied_audio[idx]:
                    return candidate
            return None
        while video_fill_ptr < len(video_fill_candidates):
            candidate = video_fill_candidates[video_fill_ptr]
            video_fill_ptr += 1
            idx = candidate[2]
            if not occupied_video[idx]:
                    return candidate
        return None

    preferred_fill_modality = "audio" if a_len <= v_len else "video"
    fallback_fill_modality = "video" if preferred_fill_modality == "audio" else "audio"

    # Phase 3: fill the remaining budget from residual tokens.
    while kept_units < total_budget:
        candidate = _pop_fill_candidate(preferred_fill_modality)
        if candidate is None:
            candidate = _pop_fill_candidate(fallback_fill_modality)
        if candidate is None:
            break

        _, modality, idx = candidate
        if modality == "audio":
            audio_keep[idx] = True
            occupied_audio[idx] = True
        else:
            video_keep[idx] = True
            occupied_video[idx] = True
        kept_units += 1

    # Pass 4: residual clustering for unselected tokens
    for w in range(num_windows):
        v_start, v_end = v_bounds[w], v_bounds[w + 1]
        a_start, a_end = a_bounds[w], a_bounds[w + 1]

        v_slice = video_feature[v_start:v_end]
        a_slice = audio_feature[a_start:a_end]

        v_count = v_slice.size(0)
        a_count = a_slice.size(0)

        if v_count > 0:
            v_keep_local = video_keep[v_start:v_end].clone()
            v_unselected = ~v_keep_local
            if v_unselected.any():
                un_idx = torch.nonzero(v_unselected, as_tuple=True)[0]
                k = int(math.ceil(un_idx.numel() * 0.1))
                rep_local, rep_centers = _cluster_merge(v_slice[un_idx], k, 20)
                for i in range(rep_local.numel()):
                    sel_rel = un_idx[rep_local[i]]
                    v_keep_local[sel_rel] = True
                    flat_embeds[video_indices[v_start + sel_rel]] = rep_centers[i]
            video_keep[v_start:v_end] = v_keep_local

        if a_count > 0:
            a_keep_local = audio_keep[a_start:a_end].clone()
            a_unselected = ~a_keep_local
            if a_unselected.any():
                un_idx = torch.nonzero(a_unselected, as_tuple=True)[0]
                k = int(math.ceil(un_idx.numel() * 0.1))
                rep_local, rep_centers = _cluster_merge(a_slice[un_idx], k, 20)
                for i in range(rep_local.numel()):
                    sel_rel = un_idx[rep_local[i]]
                    a_keep_local[sel_rel] = True
                    flat_embeds[audio_indices[a_start + sel_rel]] = rep_centers[i]
            audio_keep[a_start:a_end] = a_keep_local

    global_mask = torch.ones(flat_embeds.size(0), dtype=torch.bool, device=device)
    if video_indices.numel() > 0:
        global_mask[video_indices] = video_keep
    if audio_indices.numel() > 0:
        global_mask[audio_indices] = audio_keep

    if is_batched:
        input_embeds_out = flat_embeds.reshape(B, L, D)
    else:
        input_embeds_out = flat_embeds

    return input_embeds_out, global_mask

