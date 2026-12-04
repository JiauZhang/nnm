from conippets.config import Config


def lcnet_config(stem_type="dual_branch", last_stride=2):
    return Config(
        stem_type=stem_type,
        stem_channels=[3, 8, 16],
        hidden_act="hardswish",
        reduction=4,
        use_learnable_affine_block=False,
        stages=[
            [{"kernel_size": 3, "out_channels": 16, "stride": 1, "use_se": True}],
            [{"kernel_size": 3, "out_channels": 32, "stride": 2, "use_se": False}],
            [{"kernel_size": 3, "out_channels": 64, "stride": 2, "use_se": False}],
            [{"kernel_size": 3, "out_channels": 128, "stride": last_stride, "use_se": False}],
        ],
        out_indices=[1, 2, 3, 4],
    )


def det_rse_fpn_config():
    return Config(
        backbone_config=lcnet_config(),
        neck_config=Config(
            out_channels=32,
            reduction=4,
            dilated_kernel_size=5,
            interpolate_mode="nearest",
            upsample_scales=[1, 2, 4, 8],
        ),
        head_config=Config(kernel_list=[3, 2, 2]),
    )


def det_intraclass_config():
    return Config(
        backbone_config=lcnet_config(),
        neck_config=Config(
            out_channels=32,
            reduction=4,
            interpolate_mode="nearest",
            upsample_scales=[1, 2, 4, 8],
            intraclass=Config(
                reduce_factor=2,
                kernels={
                    "symmetric": {"long": [5, 5], "mid": [3, 3], "short": [3, 3]},
                    "vertical": {"long": [5, 1], "mid": [3, 1], "short": [3, 1]},
                    "horizontal": {"long": [1, 5], "mid": [1, 3], "short": [1, 3]},
                },
            ),
        ),
        head_config=Config(kernel_list=[3, 2, 2]),
    )


def rec_conv_config():
    return Config(
        backbone_config=lcnet_config(last_stride=1),
        head_config=Config(hidden_size=32, out_channels=50, hidden_act="silu"),
    )


def rec_svtr_config():
    return Config(
        backbone_config=lcnet_config(last_stride=1),
        head_config=Config(
            hidden_size=32,
            out_channels=50,
            hidden_act="silu",
            depth=1,
            mlp_ratio=2.0,
            conv_kernel_size=[1, 5],
            num_attention_heads=4,
            qkv_bias=True,
            layer_norm_eps=1e-6,
        ),
    )


def hgnet_config():
    return Config(
        stem_channels=[3, 8, 16],
        hidden_act="relu",
        use_learnable_affine_block=False,
        out_indices=[2, 3, 4],
        stages=[
            Config(
                mid_channels=16,
                out_channels=32,
                num_blocks=1,
                num_layers=2,
                kernel_size=3,
                downsample=False,
                downsample_stride=2,
                light=False,
                drop_path=0.0,
            ),
            Config(
                mid_channels=16,
                out_channels=64,
                num_blocks=1,
                num_layers=2,
                kernel_size=3,
                downsample=True,
                downsample_stride=2,
                light=False,
                drop_path=0.0,
            ),
            Config(
                mid_channels=16,
                out_channels=64,
                num_blocks=2,
                num_layers=2,
                kernel_size=5,
                downsample=True,
                downsample_stride=2,
                light=True,
                drop_path=0.0,
            ),
            Config(
                mid_channels=16,
                out_channels=128,
                num_blocks=1,
                num_layers=2,
                kernel_size=5,
                downsample=True,
                downsample_stride=2,
                light=True,
                drop_path=0.0,
            ),
        ],
    )


def doclayout_config():
    return Config(
        backbone_config=hgnet_config(),
        hidden_size=32,
        num_labels=3,
        num_coords=10,
        num_queries=4,
        num_feature_levels=3,
        num_denoising=0,
        normalize_before=False,
        dropout=0.0,
        layer_norm_eps=1e-5,
        batch_norm_eps=1e-5,
        encode_proj_layers=[2],
        encoder_hidden_dim=32,
        encoder_attention_heads=4,
        encoder_ffn_dim=64,
        encoder_layers=1,
        encoder_activation_function="gelu",
        decoder_attention_heads=4,
        decoder_ffn_dim=64,
        decoder_layers=2,
        decoder_n_points=2,
        decoder_activation_function="relu",
        hidden_expansion=1.0,
        activation_function="silu",
        global_pointer_head_size=8,
        gp_dropout_value=0.0,
        s2r_steps=2,
        s2r_damping=0.5,
        s2r_closure_weight_init=0.0,
        deform_pred=True,
        deform_level=1,
        deform_kbins=5,
        deform_krange=1.5,
        deform_conv_width=8,
    )
