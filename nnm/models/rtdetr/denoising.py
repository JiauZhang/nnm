import torch
from torchvision.ops import box_convert


def build_denoising_queries(targets, num_labels, num_denoising, label_noise_ratio, box_noise_scale, class_embed, device):
    num_gts = [len(target["labels"]) for target in targets]
    max_gt_num = max(num_gts, default=0)
    if num_denoising <= 0 or max_gt_num == 0:
        return None
    num_group = max(1, num_denoising // max_gt_num)
    batch = len(num_gts)
    labels = torch.full([batch, max_gt_num], num_labels, dtype=torch.int32, device=device)
    boxes = torch.zeros([batch, max_gt_num, 4], device=device)
    valid = torch.zeros([batch, max_gt_num], dtype=torch.bool, device=device)
    for index, target in enumerate(targets):
        count = num_gts[index]
        if count > 0:
            labels[index, :count] = target["labels"]
            boxes[index, :count] = target["boxes"]
            valid[index, :count] = True
    labels = labels.tile([1, 2 * num_group])
    boxes = boxes.tile([1, 2 * num_group, 1])
    valid = valid.tile([1, 2 * num_group])
    negative = torch.zeros([batch, max_gt_num * 2, 1], device=device)
    negative[:, max_gt_num:] = 1
    negative = negative.tile([1, num_group, 1])
    if label_noise_ratio > 0:
        mask = torch.rand_like(labels, dtype=torch.float) < (label_noise_ratio * 0.5)
        noise = torch.randint_like(labels, 0, num_labels)
        labels = torch.where(mask & valid, noise, labels)
    if box_noise_scale > 0:
        corners = box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
        diff = torch.tile(boxes[..., 2:] * 0.5, [1, 1, 2]) * box_noise_scale
        sign = torch.randint_like(boxes, 0, 2) * 2.0 - 1.0
        part = torch.rand_like(boxes)
        part = (part + 1.0) * negative + part * (1 - negative)
        corners = corners + sign * part * diff
        boxes = box_convert(corners, in_fmt="xyxy", out_fmt="cxcywh").clamp(0, 1)
    positive = (1 - negative).squeeze(-1) * valid
    positive_index = torch.split(torch.nonzero(positive)[:, 1], [count * num_group for count in num_gts])
    return {
        "queries": class_embed(labels.to(torch.int64)),
        "reference": boxes,
        "positive_index": positive_index,
        "num_group": num_group,
        "num_denoising": int(max_gt_num * 2 * num_group),
    }
