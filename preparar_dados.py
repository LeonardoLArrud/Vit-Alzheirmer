from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


ROTULOS = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
EXTENSOES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
RESOLUCAO_PADRAO = 224


def montar_transformacoes(resolucao=RESOLUCAO_PADRAO):
    return transforms.Compose(
        [
            transforms.Resize((resolucao, resolucao)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


class ConjuntoDadosMRI(Dataset):
    def __init__(self, caminhos, rotulos, transform=None):
        self.caminhos = [Path(p) for p in caminhos]
        self.rotulos = rotulos
        self.transform = transform

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, idx):
        imagem = Image.open(self.caminhos[idx]).convert("RGB")
        if self.transform:
            imagem = self.transform(imagem)
        return imagem, self.rotulos[idx]


def listar_imagens(diretorio="./data", rotulos=None):
    rotulos = rotulos or ROTULOS
    raiz = Path(diretorio)
    caminhos, etiquetas = [], []

    for indice, nome_classe in enumerate(rotulos):
        pasta_classe = raiz / nome_classe
        if not pasta_classe.exists():
            raise FileNotFoundError(f"Diretorio da classe nao encontrado: {pasta_classe}")

        for caminho in sorted(pasta_classe.rglob("*")):
            if caminho.suffix.lower() in EXTENSOES_VALIDAS:
                caminhos.append(str(caminho))
                etiquetas.append(indice)

    if not caminhos:
        raise ValueError(f"Nenhuma imagem encontrada em {raiz}")

    return caminhos, etiquetas


def montar_conjuntos(diretorio="./data", proporcao_val=0.2, semente=42, resolucao=RESOLUCAO_PADRAO):
    caminhos, etiquetas = listar_imagens(diretorio)
    c_treino, c_val, r_treino, r_val = train_test_split(
        caminhos,
        etiquetas,
        test_size=proporcao_val,
        stratify=etiquetas,
        random_state=semente,
    )

    transform = montar_transformacoes(resolucao)
    conjunto_treino = ConjuntoDadosMRI(c_treino, r_treino, transform=transform)
    conjunto_val = ConjuntoDadosMRI(c_val, r_val, transform=transform)
    return conjunto_treino, conjunto_val


def criar_carregadores(
    diretorio="./data",
    tam_lote=32,
    proporcao_val=0.2,
    semente=42,
    resolucao=RESOLUCAO_PADRAO,
    num_workers=0,
):
    conjunto_treino, conjunto_val = montar_conjuntos(diretorio, proporcao_val, semente, resolucao)
    carregador_treino = DataLoader(
        conjunto_treino,
        batch_size=tam_lote,
        shuffle=True,
        num_workers=num_workers,
    )
    carregador_val = DataLoader(
        conjunto_val,
        batch_size=tam_lote,
        shuffle=False,
        num_workers=num_workers,
    )
    return carregador_treino, carregador_val
