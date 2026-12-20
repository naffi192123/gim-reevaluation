"""Frozen feature extractors: ImageNet baselines and pathology foundation models.

Every entry returns a callable mapping a float tensor (B,3,224,224) in [0,1] to a (B,D) embedding.
Gated Hugging Face models need an approved access request on the model page; `available()` checks it.
Embedding choices follow each model card.
"""
import torch

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

REGISTRY = {
    # name: (group, hub id, params note)
    "vit_base": ("imagenet", "timm/vit_base_patch16_224.augreg2_in21k_ft_in1k", "ViT-B/16, 86M"),
    "convnext_tiny": ("imagenet", "timm/convnext_tiny.fb_in1k", "ConvNeXt-T, 28M"),
    "swin_tiny": ("imagenet", "timm/swin_tiny_patch4_window7_224.ms_in1k", "Swin-T, 28M"),
    "phikon": ("pathology", "owkin/phikon", "ViT-B/16 iBOT, 86M, TCGA 40M tiles"),
    "phikon_v2": ("pathology", "owkin/phikon-v2", "ViT-L/16 DINOv2, 300M, 460M tiles"),
    "virchow2": ("pathology", "paige-ai/Virchow2", "ViT-H/14 DINOv2, 632M, 3.1M WSIs"),
    "hoptimus0": ("pathology", "bioptimus/H-optimus-0", "ViT-g/14 DINOv2, 1.1B, 500k WSIs"),
    "midnight": ("pathology", "kaiko-ai/midnight", "ViT-g/14 DINOv2, 1.1B, 12k WSIs"),
    "uni2h": ("pathology", "MahmoodLab/UNI2-h", "ViT-H/14 DINOv2, 681M, 350k WSIs (gated)"),
    "conch": ("pathology", "MahmoodLab/CONCH", "ViT-B/16 vision-language, 1.17M pairs (gated)"),
    "hoptimus1": ("pathology", "bioptimus/H-optimus-1", "ViT-g/14 DINOv2, 1.1B, 1M WSIs (gated)"),
    "gigapath": ("pathology", "prov-gigapath/prov-gigapath", "ViT-g/14 DINOv2, 1.1B, 171k WSIs (gated)"),
}


def available(name):
    """True if the weights can be fetched with the current Hugging Face login."""
    from huggingface_hub import hf_hub_download
    repo = REGISTRY[name][1]
    try:
        f = "meta.yaml" if name == "conch" else "config.json"
        hf_hub_download(repo, f)
        return True
    except Exception:
        return False


class _Wrap(torch.nn.Module):
    def __init__(self, model, mean, std, fn):
        super().__init__()
        self.model, self.fn = model, fn
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x):                     # x in [0,1]
        x = (x - self.mean) / self.std
        if next(self.model.parameters()).dtype == torch.float16:
            x = x.half()
        return self.fn(self.model, x).float()


def _timm(hub, **kw):
    import timm
    return timm.create_model(f"hf-hub:{hub}", pretrained=True, num_classes=0, **kw)


def load(name, device="cuda"):
    from timm.layers import SwiGLUPacked
    group, hub, _ = REGISTRY[name]
    mean, std = IMAGENET
    if group == "imagenet":
        m = _timm(hub)
        cfg = m.pretrained_cfg
        mean, std = cfg["mean"], cfg["std"]
        fn = lambda m, x: m(x)
    elif name == "phikon":
        from transformers import ViTModel
        m = ViTModel.from_pretrained(hub, add_pooling_layer=False)
        fn = lambda m, x: m(pixel_values=x).last_hidden_state[:, 0]
    elif name == "phikon_v2":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(hub)
        fn = lambda m, x: m(pixel_values=x).last_hidden_state[:, 0]
    elif name == "virchow2":
        m = _timm(hub, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
        def fn(m, x):                          # class token ++ mean of patch tokens (skip 4 registers)
            t = m.forward_features(x)
            return torch.cat([t[:, 0], t[:, 5:].mean(1)], 1)
    elif name in ("hoptimus0", "hoptimus1"):
        m = _timm(hub, init_values=1e-5, dynamic_img_size=False)
        mean, std = (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)
        fn = lambda m, x: m(x)
    elif name == "midnight":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(hub)
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        def fn(m, x):                          # class token ++ mean patch token, as in the model card
            t = m(pixel_values=x).last_hidden_state
            return torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)
    elif name == "uni2h":
        m = _timm(hub, img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                  mlp_ratio=2.66667 * 2, no_embed_class=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU,
                  reg_tokens=8, dynamic_img_size=True)
        fn = lambda m, x: m(x)
    elif name == "gigapath":
        m = _timm(hub)
        fn = lambda m, x: m(x)
    elif name == "conch":
        try:
            from conch.open_clip_custom import create_model_from_pretrained
        except ImportError as e:
            raise ImportError("CONCH needs `pip install git+https://github.com/Mahmoodlab/CONCH.git`") from e
        m, _ = create_model_from_pretrained("conch_ViT-B-16", f"hf_hub:{hub}")
        mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        fn = lambda m, x: m.encode_image(x, proj_contrast=False, normalize=False)
    else:
        raise KeyError(name)
    w = _Wrap(m.eval(), mean, std, fn)
    if sum(p.numel() for p in m.parameters()) > 2e8:      # large models: fp16 weights to fit 8 GB GPUs
        w.model.half()
    return w.to(device).eval()
