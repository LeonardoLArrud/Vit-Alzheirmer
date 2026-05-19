

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROTULOS = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _listar_arquivos(pasta_classe: Path) -> list[Path]:
    return [p for p in pasta_classe.rglob("*") if p.suffix.lower() in EXTENSOES]


def _carregar_cinza(caminho: Path) -> np.ndarray:
    return np.array(Image.open(caminho).convert("L"), dtype=np.float32)


def analisar_classe(pasta_classe: Path, nome_classe: str) -> dict:
    arquivos = _listar_arquivos(pasta_classe)
    if not arquivos:
        return {
            "classe": nome_classe,
            "total_imagens": 0,
            "largura_min": None,
            "largura_max": None,
            "altura_min": None,
            "altura_max": None,
            "pixel_media": None,
            "pixel_std": None,
            "pixel_min": None,
            "pixel_max": None,
        }

    larguras, alturas = [], []
    todas_medias, todos_stds, todos_mins, todos_maxs = [], [], [], []

    for caminho in arquivos:
        try:
            arr = _carregar_cinza(caminho)
            h, w = arr.shape
            alturas.append(h)
            larguras.append(w)
            todas_medias.append(arr.mean())
            todos_stds.append(arr.std())
            todos_mins.append(arr.min())
            todos_maxs.append(arr.max())
        except Exception as e:
            print(f"  [aviso] Ignorando {caminho.name}: {e}")

    return {
        "classe": nome_classe,
        "total_imagens": len(arquivos),
        "largura_min": int(min(larguras)),
        "largura_max": int(max(larguras)),
        "altura_min": int(min(alturas)),
        "altura_max": int(max(alturas)),
        "pixel_media": round(float(np.mean(todas_medias)), 2),
        "pixel_std": round(float(np.mean(todos_stds)), 2),
        "pixel_min": round(float(np.mean(todos_mins)), 2),
        "pixel_max": round(float(np.mean(todos_maxs)), 2),
    }


def gerar_relatorio(data_dir: str, rotulos: list[str] = None) -> pd.DataFrame:
    rotulos = rotulos or ROTULOS
    raiz = Path(data_dir)
    registros = []

    for nome in rotulos:
        pasta = raiz / nome
        if not pasta.exists():
            print(f"[aviso] Classe nao encontrada: {pasta}")
            continue
        print(f"Analisando: {nome}...")
        registros.append(analisar_classe(pasta, nome))

    if not registros:
        raise ValueError(f"Nenhuma classe encontrada em {raiz}")

    df = pd.DataFrame(registros).set_index("classe")

    print("\n--- Estatisticas por Classe ---")
    print(df.to_string())

    total = df["total_imagens"].sum()
    print(f"\nTotal de imagens: {total}")

    return df


def main():
    parser = argparse.ArgumentParser(description="Estatisticas do dataset de MRI.")
    parser.add_argument("--data-dir", default="./data", help="Diretorio raiz do dataset")
    parser.add_argument("--output", default="", help="Caminho para salvar o CSV (opcional)")
    args = parser.parse_args()

    df = gerar_relatorio(args.data_dir)

    if args.output:
        df.to_csv(args.output)
        print(f"\nRelatorio salvo em: {args.output}")


if __name__ == "__main__":
    main()
