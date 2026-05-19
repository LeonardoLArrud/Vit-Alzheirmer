from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW

from modelo_da_vit import RedeDAViT
from preparar_dados import ROTULOS, criar_carregadores


def configurar_dispositivo(dispositivo=None):
    if dispositivo:
        if dispositivo == "cuda" and not torch.cuda.is_available():
            print("CUDA indisponivel; recorrendo a CPU.")
            return "cpu"
        return dispositivo
    return "cuda" if torch.cuda.is_available() else "cpu"


def executar_epoca(modelo, carregador, criterio, dispositivo, otimizador=None):
    treinando = otimizador is not None
    modelo.train(treinando)
    perda_acumulada, acertos, total = 0.0, 0, 0

    for imagens, etiquetas in carregador:
        imagens = imagens.to(dispositivo)
        etiquetas = etiquetas.to(dispositivo)

        if treinando:
            otimizador.zero_grad()

        predicoes = modelo(imagens)
        perda = criterio(predicoes, etiquetas)

        if treinando:
            perda.backward()
            otimizador.step()

        perda_acumulada += perda.item() * etiquetas.size(0)
        classes_previstas = predicoes.argmax(dim=1)
        acertos += (classes_previstas == etiquetas).sum().item()
        total += etiquetas.size(0)

    perda_media = perda_acumulada / max(total, 1)
    acuracia = 100 * acertos / max(total, 1)
    return perda_media, acuracia


def executar_treinamento(
    data_dir="./data",
    epochs=30,
    lr=3e-4,
    batch_size=32,
    device=None,
    img_size=224,
    patch_size=16,
    embed_dim=768,
    depth=6,
    num_heads=8,
    mlp_ratio=4.0,
    dropout=0.1,
    save_path="best_model.pth",
    return_val_acc=False,
):
    dispositivo = configurar_dispositivo(device)
    treino, validacao = criar_carregadores(
        diretorio=data_dir,
        tam_lote=batch_size,
        resolucao=img_size,
    )

    modelo = RedeDAViT(
        tamanho_imagem=img_size,
        tamanho_patch=patch_size,
        num_classes=len(ROTULOS),
        dim=embed_dim,
        profundidade=depth,
        num_cabecas=num_heads,
        razao_mlp=mlp_ratio,
        dropout=dropout,
    ).to(dispositivo)

    criterio = nn.CrossEntropyLoss()
    otimizador = AdamW(modelo.parameters(), lr=lr)
    melhor_acuracia = 0.0
    caminho_saida = Path(save_path)
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)

    for epoca in range(1, epochs + 1):
        perda_t, acc_t = executar_epoca(modelo, treino, criterio, dispositivo, otimizador)

        with torch.no_grad():
            perda_v, acc_v = executar_epoca(modelo, validacao, criterio, dispositivo)

        print(
            f"Epoca {epoca}/{epochs} | "
            f"treino loss={perda_t:.4f} acc={acc_t:.2f}% | "
            f"val loss={perda_v:.4f} acc={acc_v:.2f}%"
        )

        if acc_v > melhor_acuracia:
            melhor_acuracia = acc_v
            torch.save(modelo.state_dict(), caminho_saida)
            print(f"Checkpoint salvo: {caminho_saida}")

    if return_val_acc:
        return melhor_acuracia
    return modelo


if __name__ == "__main__":
    executar_treinamento()
