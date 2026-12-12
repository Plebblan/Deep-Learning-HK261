"""Model factory (timm) and parameter counting. Same factory builds teacher and student."""
import timm


def build_model(name, num_classes, pretrained=True, drop_rate=0.2):
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes,
                             drop_rate=drop_rate)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
