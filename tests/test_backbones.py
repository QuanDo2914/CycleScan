"""The backbone registry keeps v1/v2 preprocessing unchanged."""

from torchvision import transforms

from src import backbones


def test_resnet18_preprocessing_unchanged():
    tf = backbones.eval_transform("resnet18")
    resize, crop = tf.transforms[0], tf.transforms[1]
    assert resize.size == 256 and crop.size == (224, 224)
    assert resize.interpolation == transforms.InterpolationMode.BILINEAR
    assert backbones.preload_side("resnet18") == 288


def test_img_size_override_scales_resize():
    assert backbones.sizes("resnet18", 288) == (329, 288)
    assert backbones.sizes("convnext_tiny") == (236, 224)
    assert backbones.preload_side("efficientnet_v2_s") == 384


def test_every_spec_has_blocks():
    for name, spec in backbones.SPECS.items():
        assert spec.blocks and spec.dim > 0, name
