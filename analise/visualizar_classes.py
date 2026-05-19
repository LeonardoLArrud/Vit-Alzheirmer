import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROTULOS = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CORES_CLASSES = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def _coletar_imagens(pasta: Path, maximo: int, semente: int = 42) -> list[Path]:
    candidatos = [p for p in pasta.rglob("*") if p.suffix.lower() in EXTENSOES]
    random.seed(semente)
    return random.sample(candidatos, min(maximo, len(candidatos)))


def _abrir_rgb(caminho: Path) -> np.ndarray:
    return np.array(Image.open(caminho).convert("RGB"))


def plotar_grade_amostras(data_dir: str, amostras_por_classe: int = 4, destino: str = "") -> str:
    raiz = Path(data_dir)
    fig, eixos = plt.subplots(
        len(ROTULOS), amostras_por_classe, figsize=(amostras_por_classe * 3, len(ROTULOS) * 3)
    )

    for linha, nome in enumerate(ROTULOS):
        pasta = raiz / nome
        arquivos = _coletar_imagens(pasta, amostras_por_classe) if pasta.exists() else []

        for coluna in range(amostras_por_classe):
            ax = eixos[linha][coluna]
            if coluna < len(arquivos):
                ax.imshow(_abrir_rgb(arquivos[coluna]))
            else:
                ax.set_facecolor("#eeeeee")
            ax.axis("off")
            if coluna == 0:
                ax.set_title(nome, fontsize=9, loc="left", pad=4)

    fig.suptitle("Amostras por Classe", fontsize=13, y=1.01)
    plt.tight_layout()

    caminho = Path(destino) if destino else Path("grade_amostras.png")
    plt.savefig(caminho, bbox_inches="tight", dpi=120)
    plt.close()
    print(f"Grade de amostras salva em: {caminho}")
    return str(caminho)


def plotar_histogramas(data_dir: str, max_amostras: int = 80, destino: str = "") -> str:
    raiz = Path(data_dir)
    fig, ax = plt.subplots(figsize=(9, 5))

    for nome, cor in zip(ROTULOS, CORES_CLASSES):
        pasta = raiz / nome
        if not pasta.exists():
            continue

        arquivos = _coletar_imagens(pasta, max_amostras)
        pixels = np.concatenate(
            [np.array(Image.open(f).convert("L")).ravel() for f in arquivos]
        )
        ax.hist(pixels, bins=64, alpha=0.5, label=nome, color=cor, density=True)

    ax.set_title("Distribuicao de Intensidade de Pixels por Classe")
    ax.set_xlabel("Intensidade (0–255)")
    ax.set_ylabel("Densidade")
    ax.legend(fontsize=8)
    plt.tight_layout()

    caminho = Path(destino) if destino else Path("histogramas_pixels.png")
    plt.savefig(caminho, dpi=120)
    plt.close()
    print(f"Histogramas salvos em: {caminho}")
    return str(caminho)


def plotar_distribuicao_classes(data_dir: str, destino: str = "") -> str:
    raiz = Path(data_dir)
    contagens = []
    rotulos_presentes = []

    for nome in ROTULOS:
        pasta = raiz / nome
        if not pasta.exists():
            continue
        n = sum(1 for p in pasta.rglob("*") if p.suffix.lower() in EXTENSOES)
        contagens.append(n)
        rotulos_presentes.append(nome)

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(rotulos_presentes, contagens, color=CORES_CLASSES[: len(rotulos_presentes)])

    for bar, valor in zip(bars, contagens):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(contagens) * 0.01,
            str(valor),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title("Quantidade de Imagens por Classe")
    ax.set_ylabel("Numero de imagens")
    ax.set_xticklabels(rotulos_presentes, rotation=15, ha="right")
    plt.tight_layout()

    caminho = Path(destino) if destino else Path("distribuicao_classes.png")
    plt.savefig(caminho, dpi=120)
    plt.close()
    print(f"Distribuicao salva em: {caminho}")
    return str(caminho)


def main():
    """
    Analise exploratoria visual do dataset de MRI.

    Gera tres graficos:
    1. Grade de amostras por classe (N imagens por linha).
    2. Histograma de intensidade de pixels por classe (escala de cinza).
    3. Grafico de barras com a distribuicao de imagens entre classes.
    """
    parser = argparse.ArgumentParser(description="Analise visual do dataset de MRI.")
    parser.add_argument("--data-dir", default="./data", help="Diretorio raiz do dataset")
    parser.add_argument("--amostras", type=int, default=4, help="Imagens por classe na grade")
    parser.add_argument("--output-dir", default="", help="Pasta de saida para os graficos")
    args = parser.parse_args()

    def _destino(nome_arquivo):
        if args.output_dir:
            pasta = Path(args.output_dir)
            pasta.mkdir(parents=True, exist_ok=True)
            return str(pasta / nome_arquivo)
        return nome_arquivo

    plotar_grade_amostras(args.data_dir, args.amostras, _destino("grade_amostras.png"))
    plotar_histogramas(args.data_dir, destino=_destino("histogramas_pixels.png"))
    plotar_distribuicao_classes(args.data_dir, destino=_destino("distribuicao_classes.png"))


if __name__ == "__main__":
    main()
