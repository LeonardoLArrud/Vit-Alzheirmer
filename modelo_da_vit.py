import torch.nn as nn

from atencao_deformavel import MecanismoAtencao
from embeddings_patches import ProjecaoPatch


class BlocoEncoder(nn.Module):
    def __init__(self, dim=768, num_cabecas=8, razao_mlp=4.0, dropout=0.1):
        super().__init__()
        self.norm_atencao = nn.LayerNorm(dim)
        self.atencao = MecanismoAtencao(dim=dim, num_cabecas=num_cabecas)
        self.norm_mlp = nn.LayerNorm(dim)

        dim_oculta = int(dim * razao_mlp)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim_oculta),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_oculta, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.atencao(self.norm_atencao(x))
        x = x + self.mlp(self.norm_mlp(x))
        return x


class RedeDAViT(nn.Module):
    def __init__(
        self,
        tamanho_imagem=224,
        tamanho_patch=16,
        canais=3,
        num_classes=4,
        dim=768,
        profundidade=6,
        num_cabecas=8,
        razao_mlp=4.0,
        dropout=0.1,
    ):
        super().__init__()
        self.embedding = ProjecaoPatch(tamanho_imagem, tamanho_patch, canais, dim)
        self.encoder = nn.Sequential(
            *[BlocoEncoder(dim, num_cabecas, razao_mlp, dropout) for _ in range(profundidade)]
        )
        self.normalizacao = nn.LayerNorm(dim)
        self.cabeca = nn.Linear(dim, num_classes)

    def forward(self, x):
        tokens = self.embedding(x)
        representacao = self.encoder(tokens)
        representacao = self.normalizacao(representacao)
        vetor_global = representacao.mean(dim=1)
        return self.cabeca(vetor_global)
