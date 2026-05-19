import torch
import torch.nn as nn


class MecanismoAtencao(nn.Module):
    def __init__(self, dim=768, num_cabecas=8, grade_patches=14):
        super().__init__()
        if dim % num_cabecas != 0:
            raise ValueError("dim deve ser multiplo de num_cabecas.")

        self.dim = dim
        self.num_cabecas = num_cabecas
        self.dim_cabeca = dim // num_cabecas
        self.escala = self.dim_cabeca ** -0.5
        self.grade_patches = grade_patches

        self.projecao_qkv = nn.Linear(dim, dim * 3)
        self.saida = nn.Linear(dim, dim)

        n_patches = grade_patches * grade_patches
        self.deslocamentos = nn.Parameter(torch.randn(1, num_cabecas, n_patches, 2) * 0.02)
        self.pesos_atencao = None

    def _calcular_vies_espacial(self, n_tokens):
        if n_tokens != self.deslocamentos.shape[2]:
            return 0

        dx = self.deslocamentos[..., 0]
        dy = self.deslocamentos[..., 1]
        return (dx @ dx.transpose(-2, -1)) + (dy @ dy.transpose(-2, -1))

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.projecao_qkv(x).reshape(B, T, 3, self.num_cabecas, self.dim_cabeca)

        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        logits = (q @ k.transpose(-2, -1)) * self.escala + self._calcular_vies_espacial(T)
        atencao = logits.softmax(dim=-1)
        self.pesos_atencao = atencao.detach()

        agregado = atencao @ v
        agregado = agregado.transpose(1, 2).reshape(B, T, D)
        return self.saida(agregado)
