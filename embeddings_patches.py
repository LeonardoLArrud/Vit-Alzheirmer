import torch
import torch.nn as nn


class ProjecaoPatch(nn.Module):
    def __init__(self, tamanho_imagem=224, tamanho_patch=16, canais=3, dim=768):
        super().__init__()
        if tamanho_imagem % tamanho_patch != 0:
            raise ValueError("tamanho_imagem deve ser divisivel por tamanho_patch.")

        self.tamanho_imagem = tamanho_imagem
        self.tamanho_patch = tamanho_patch
        self.total_patches = (tamanho_imagem // tamanho_patch) ** 2

        self.conv_projecao = nn.Conv2d(
            canais,
            dim,
            kernel_size=tamanho_patch,
            stride=tamanho_patch,
        )
        self.embedding_posicional = nn.Parameter(
            torch.randn(1, self.total_patches, dim) * 0.02
        )

    def forward(self, x):
        tokens = self.conv_projecao(x).flatten(2).transpose(1, 2)
        return tokens + self.embedding_posicional
