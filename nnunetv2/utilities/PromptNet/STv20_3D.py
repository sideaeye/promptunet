import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetEncoder3D(nn.Module):
    def __init__(self, in_ch=1, features=None):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256, 320, 320]
        self.layers = nn.ModuleList()
        self.pool = nn.MaxPool3d(2)
        in_c = in_ch
        for f in features:
            self.layers.append(ConvBlock3D(in_c, f))
            in_c = f

    def forward(self, x):
        skips = []
        for layer in self.layers:
            x = layer(x)
            skips.append(x)
            x = self.pool(x)
        return skips


class LightPromptFusion3D(nn.Module):
    def __init__(self, prompt_ch, out_ch, reduction=8):
        super().__init__()
        self.prompt_proj = nn.Conv3d(prompt_ch, out_ch, 1)
        self.interact_conv = nn.Sequential(
            nn.Conv3d(out_ch * 2, out_ch, 3, padding=1, groups=4),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(out_ch, out_ch // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch // reduction, out_ch, 1),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv3d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )
        self.out_conv = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, prompt, target_size):
        prompt = F.interpolate(prompt, size=target_size, mode='trilinear', align_corners=False)
        prompt_proj = self.prompt_proj(prompt)
        fused = self.interact_conv(torch.cat([x, prompt_proj], dim=1))
        ca = self.channel_att(fused)
        fused = fused * ca
        avg_pool = fused.mean(1, keepdim=True)
        max_pool, _ = fused.max(1, keepdim=True)
        sa = self.spatial_att(torch.cat([avg_pool, max_pool], dim=1))
        fused = fused * sa
        return self.out_conv(fused)


class UNetDecoder3D(nn.Module):
    def __init__(self, features=None, num_classes=1, deep_supervision=False, prompt_channels=128):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256, 320, 320]
        self.deep_supervision = deep_supervision
        self.upconvs = nn.ModuleList()
        self.convs = nn.ModuleList()
        self.seg_heads = nn.ModuleList()
        self.prompt_fusion = LightPromptFusion3D(prompt_ch=prompt_channels, out_ch=features[-1])

        for i in range(len(features) - 1, 0, -1):
            in_ch, out_ch = features[i], features[i - 1]
            self.upconvs.append(nn.ConvTranspose3d(in_ch, out_ch, 2, stride=2))
            self.convs.append(nn.Sequential(
                nn.Conv3d(out_ch * 2, out_ch, 3, padding=1),
                nn.BatchNorm3d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv3d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm3d(out_ch),
                nn.ReLU(inplace=True)
            ))
            self.seg_heads.append(nn.Conv3d(out_ch, num_classes, 1))

    def forward(self, skips, prompt_map=None):
        x = skips[-1]
        if prompt_map is not None:
            x = self.prompt_fusion(x, prompt_map, target_size=x.shape[2:])
        seg_outputs = []
        for i in range(len(self.upconvs)):
            x = self.upconvs[i](x)
            skip = skips[-2 - i]
            x = torch.cat([x, skip], dim=1)
            x = self.convs[i](x)
            seg_outputs.append(self.seg_heads[i](x))
        seg_outputs = seg_outputs[::-1]
        return seg_outputs if self.deep_supervision else seg_outputs[0]


class AutoPromptEncoder3D(nn.Module):
    def __init__(self, num_classes=3, embed_dim=128, feat_size=(16, 64, 64)):
        super().__init__()
        self.embed_dim = embed_dim
        self.feat_size = feat_size
        self.class_embed = nn.Embedding(num_classes, embed_dim)
        self.saliency_conv = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, 3, padding=1),
            nn.Sigmoid()
        )
        self.coord_proj = nn.Conv3d(3, embed_dim, 1)

    def forward(self, x):
        B, _, _, _, _ = x.shape
        Dt, Ht, Wt = self.feat_size
        device = x.device

        saliency = self.saliency_conv(x)
        saliency = F.interpolate(saliency, size=(Dt, Ht, Wt), mode='trilinear', align_corners=False)

        zz, yy, xx = torch.meshgrid(
            torch.linspace(0, 1, Dt, device=device),
            torch.linspace(0, 1, Ht, device=device),
            torch.linspace(0, 1, Wt, device=device),
            indexing="ij"
        )
        coord_feat = torch.stack([xx, yy, zz], dim=0).unsqueeze(0).repeat(B, 1, 1, 1, 1)
        coord_emb = self.coord_proj(coord_feat)

        kidney_emb = self.class_embed(torch.tensor(1, device=device))
        tumor_emb = self.class_embed(torch.tensor(2, device=device))
        class_map = saliency * tumor_emb.view(1, self.embed_dim, 1, 1, 1) + \
                    (1 - saliency) * kidney_emb.view(1, self.embed_dim, 1, 1, 1)

        prompt_map = coord_emb + class_map
        prompt_map = (prompt_map - prompt_map.mean(dim=(2, 3, 4), keepdim=True)) / \
                     (prompt_map.std(dim=(2, 3, 4), keepdim=True) + 1e-6)
        return prompt_map


class DualStreamSegModel3D(nn.Module):
    def __init__(self, num_classes=3, prompt_embed_dim=128, deep_supervision=False):
        super().__init__()
        self.encoder = UNetEncoder3D(in_ch=1)
        self.decoder = UNetDecoder3D(num_classes=num_classes,
                                     deep_supervision=deep_supervision,
                                     prompt_channels=prompt_embed_dim)
        self.prompt_encoder = AutoPromptEncoder3D(num_classes=num_classes,
                                                   embed_dim=prompt_embed_dim)

    def forward(self, x):
        skips = self.encoder(x)
        prompt_map = self.prompt_encoder(x)
        return self.decoder(skips, prompt_map)
