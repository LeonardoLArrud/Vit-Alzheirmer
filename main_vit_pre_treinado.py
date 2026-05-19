from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import AdamW

from atencao_deformavel import MecanismoAtencao
from preparar_dados import ROTULOS, criar_carregadores


PASTA_DADOS = "./data"
PASTA_SAIDA = "outputs"
CAMINHO_MODELO = "vit_pre_treinado_da_vit.pth"

MODELO_BASE = "google/vit-base-patch32-384"
TAMANHO_IMAGEM = 384
TAMANHO_PATCH = 32
TAMANHO_LOTE = 8
EPOCAS = 20
TAXA_APRENDIZADO = 5e-5
NUM_CABECAS = 8
DROPOUT = 0.1
CONGELAR_BACKBONE = False
DISPOSITIVO = None


def escolher_dispositivo():
    if DISPOSITIVO:
        return DISPOSITIVO
    return "cuda" if torch.cuda.is_available() else "cpu"


class DAViTPreTreinado(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            from transformers import ViTModel
        except ImportError as erro:
            raise ImportError("Instale transformers para usar o ViT pre-treinado.") from erro

        self.vit = ViTModel.from_pretrained(
            MODELO_BASE,
            add_pooling_layer=False,
            hidden_dropout_prob=DROPOUT,
            attention_probs_dropout_prob=DROPOUT,
        )

        dim = self.vit.config.hidden_size
        grade = TAMANHO_IMAGEM // TAMANHO_PATCH

        self.norm = nn.LayerNorm(dim)
        self.atencao_deformavel = MecanismoAtencao(
            dim=dim,
            num_cabecas=NUM_CABECAS,
            grade_patches=grade,
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.classificador = nn.Linear(dim, len(ROTULOS))

        if CONGELAR_BACKBONE:
            for parametro in self.vit.parameters():
                parametro.requires_grad = False

    def forward(self, imagens):
        saida = self.vit(
            pixel_values=imagens,
            output_attentions=True,
            interpolate_pos_encoding=True,
        )

        # A atencao deformavel entra sobre os patches do ViT pre-treinado.
        patches = saida.last_hidden_state[:, 1:, :]
        patches = patches + self.atencao_deformavel(self.norm(patches))
        vetor = patches.mean(dim=1)
        return self.classificador(self.dropout(vetor))


def executar_epoca(modelo, carregador, criterio, dispositivo, otimizador=None):
    treinando = otimizador is not None
    modelo.train(treinando)
    perda_total, acertos, total = 0.0, 0, 0

    for imagens, rotulos in carregador:
        imagens = imagens.to(dispositivo)
        rotulos = rotulos.to(dispositivo)

        if treinando:
            otimizador.zero_grad()

        saidas = modelo(imagens)
        perda = criterio(saidas, rotulos)

        if treinando:
            perda.backward()
            otimizador.step()

        perda_total += perda.item() * rotulos.size(0)
        acertos += (saidas.argmax(dim=1) == rotulos).sum().item()
        total += rotulos.size(0)

    return perda_total / max(total, 1), 100 * acertos / max(total, 1)


def treinar(modelo, treino, validacao, dispositivo):
    criterio = nn.CrossEntropyLoss()
    otimizador = AdamW(modelo.parameters(), lr=TAXA_APRENDIZADO)
    melhor_acc = 0.0

    for epoca in range(1, EPOCAS + 1):
        perda_t, acc_t = executar_epoca(modelo, treino, criterio, dispositivo, otimizador)

        with torch.no_grad():
            perda_v, acc_v = executar_epoca(modelo, validacao, criterio, dispositivo)

        print(
            f"Epoca {epoca}/{EPOCAS} | "
            f"treino loss={perda_t:.4f} acc={acc_t:.2f}% | "
            f"val loss={perda_v:.4f} acc={acc_v:.2f}%"
        )

        if acc_v > melhor_acc:
            melhor_acc = acc_v
            torch.save(modelo.state_dict(), CAMINHO_MODELO)
            print(f"Modelo salvo: {CAMINHO_MODELO}")


def avaliar(modelo, validacao, dispositivo):
    verdadeiros, previstos = [], []
    modelo.eval()

    with torch.no_grad():
        for imagens, rotulos in validacao:
            saidas = modelo(imagens.to(dispositivo))
            verdadeiros.extend(rotulos.numpy())
            previstos.extend(saidas.argmax(dim=1).cpu().numpy())

    print("\nRelatorio de classificacao:\n")
    print(
        classification_report(
            verdadeiros,
            previstos,
            labels=list(range(len(ROTULOS))),
            target_names=ROTULOS,
            zero_division=0,
        )
    )

    pasta_saida = Path(PASTA_SAIDA)
    pasta_saida.mkdir(parents=True, exist_ok=True)
    matriz = confusion_matrix(verdadeiros, previstos, labels=list(range(len(ROTULOS))))

    plt.figure(figsize=(7, 6))
    sns.heatmap(matriz, annot=True, fmt="d", cmap="YlGnBu", xticklabels=ROTULOS, yticklabels=ROTULOS)
    plt.title("Matriz de Confusao - ViT Pre-treinado DA")
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(pasta_saida / "vit_pre_treinado_matriz_confusao.png")
    plt.close()


def salvar_mapa_atencao(modelo, validacao, dispositivo):
    imagens, _ = next(iter(validacao))
    imagem = imagens[0].to(dispositivo)

    modelo.eval()
    with torch.no_grad():
        _ = modelo(imagem.unsqueeze(0))
        pesos = modelo.atencao_deformavel.pesos_atencao

    mapa = pesos.mean(dim=1).mean(dim=1).squeeze(0).cpu().numpy()
    lado = int(np.sqrt(mapa.shape[0]))
    mapa = mapa.reshape(lado, lado)
    mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)

    mascara = Image.fromarray(np.uint8(mapa * 255)).resize(
        (TAMANHO_IMAGEM, TAMANHO_IMAGEM),
        Image.BILINEAR,
    )
    mascara = np.array(mascara) / 255.0

    img = imagem.cpu().permute(1, 2, 0).numpy()
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    calor = plt.get_cmap("jet")(mascara)[..., :3]

    pasta_saida = Path(PASTA_SAIDA)
    pasta_saida.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.imshow(np.clip(0.55 * img + 0.45 * calor, 0, 1))
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(pasta_saida / "vit_pre_treinado_mapa_atencao.png", bbox_inches="tight", pad_inches=0)
    plt.close()


def main():
    dispositivo = escolher_dispositivo()
    treino, validacao = criar_carregadores(
        diretorio=PASTA_DADOS,
        tam_lote=TAMANHO_LOTE,
        resolucao=TAMANHO_IMAGEM,
    )

    modelo = DAViTPreTreinado().to(dispositivo)

    print("Treinando ViT pre-treinado com atencao deformavel")
    treinar(modelo, treino, validacao, dispositivo)

    modelo.load_state_dict(torch.load(CAMINHO_MODELO, map_location=dispositivo))

    print("Avaliando ViT pre-treinado")
    avaliar(modelo, validacao, dispositivo)

    print("Salvando mapa de atencao")
    salvar_mapa_atencao(modelo, validacao, dispositivo)

    print("Fim do fluxo do ViT pre-treinado.")


if __name__ == "__main__":
    main()
