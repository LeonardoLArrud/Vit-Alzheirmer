import argparse
from pathlib import Path

import numpy as np
from PIL import Image


SERIES_ADNI = [
    ("1_CN", "AXIAL_DCM", "AXIAL_JPG", "CN_AX_"),
    ("1_CN", "SAGITTAL_DCM", "SAGITTAL_JPG", "CN_SA_"),
    ("1_CN", "CORONAL_DCM", "CORONAL_JPG", "CN_CO_"),
    ("2_EMCI", "AXIAL_DCM", "AXIAL_JPG", "EM_AX_"),
    ("2_EMCI", "SAGITTAL_DCM", "SAGITTAL_JPG", "EM_SA_"),
    ("2_EMCI", "CORONAL_DCM", "CORONAL_JPG", "EM_CO_"),
    ("3_MCI", "AXIAL_DCM", "AXIAL_JPG", "MC_AX_"),
    ("3_MCI", "SAGITTAL_DCM", "SAGITTAL_JPG", "MC_SA_"),
    ("3_MCI", "CORONAL_DCM", "CORONAL_JPG", "MC_CO_"),
    ("4_LMCI", "AXIAL_DCM", "AXIAL_JPG", "LM_AX_"),
    ("4_LMCI", "SAGITTAL_DCM", "SAGITTAL_JPG", "LM_SA_"),
    ("4_LMCI", "CORONAL_DCM", "CORONAL_JPG", "LM_CO_"),
    ("5_AD", "AXIAL_DCM", "AXIAL_JPG", "AD_AX_"),
    ("5_AD", "SAGITTAL_DCM", "SAGITTAL_JPG", "AD_SA_"),
    ("5_AD", "CORONAL_DCM", "CORONAL_JPG", "AD_CO_"),
]


def normalizar_pixels(arr):
    arr = arr.astype(np.float32)
    minimo, maximo = arr.min(), arr.max()
    if minimo == maximo:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - minimo) / (maximo - minimo) * 255).astype(np.uint8)


def converter_dicom(entrada, saida, prefixo=""):
    import pydicom

    pasta_entrada = Path(entrada)
    pasta_saida = Path(saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)
    total = 0

    for arquivo in sorted(pasta_entrada.glob("*.dcm")):
        dcm = pydicom.dcmread(arquivo)
        pixels = dcm.pixel_array

        if pixels.ndim == 3:
            pixels = pixels[:, :, 0]

        imagem = Image.fromarray(normalizar_pixels(pixels), mode="L")
        imagem.save(pasta_saida / f"{prefixo}{arquivo.stem}.jpg")
        total += 1

    print(f"{total} arquivos convertidos: {pasta_entrada} -> {pasta_saida}")
    return total


def processar_layout_adni(raiz_dataset):
    raiz = Path(raiz_dataset)
    total_geral = 0
    for classe, pasta_dcm, pasta_jpg, pref in SERIES_ADNI:
        origem = raiz / classe / pasta_dcm
        destino = raiz / classe / pasta_jpg
        if origem.exists():
            total_geral += converter_dicom(origem, destino, pref)
    print(f"Total convertido: {total_geral}")
    return total_geral


def criar_parser():
    parser = argparse.ArgumentParser(description="Converte arquivos DICOM para JPEG.")
    parser.add_argument("--input-dir", help="Diretorio com arquivos .dcm")
    parser.add_argument("--output-dir", help="Diretorio de destino para .jpg")
    parser.add_argument("--prefix", default="", help="Prefixo dos arquivos de saida")
    parser.add_argument("--dataset-root", help="Raiz no layout ADNI padrao")
    return parser


if __name__ == "__main__":
    args = criar_parser().parse_args()
    if args.dataset_root:
        processar_layout_adni(args.dataset_root)
    elif args.input_dir and args.output_dir:
        converter_dicom(args.input_dir, args.output_dir, args.prefix)
    else:
        raise SystemExit("Informe --dataset-root ou --input-dir com --output-dir.")
