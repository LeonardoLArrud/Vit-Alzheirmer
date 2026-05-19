from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

from modelo_da_vit import RedeDAViT
from preparar_dados import ROTULOS, criar_carregadores
from treinar import configurar_dispositivo


def carregar_modelo(
    caminho_modelo="best_model.pth",
    device=None,
    img_size=224,
    patch_size=16,
    embed_dim=768,
    depth=6,
    num_heads=8,
    mlp_ratio=4.0,
    dropout=0.1,
):
    dispositivo = configurar_dispositivo(device)
    modelo = RedeDAViT(
        tamanho_imagem=img_size,
        tamanho_patch=patch_size,
        num_classes=len(ROTULOS),
        dim=embed_dim,
        profundidade=depth,
        num_cabecas=num_heads,
        razao_mlp=mlp_ratio,
        dropout=dropout,
    )
    modelo.load_state_dict(torch.load(caminho_modelo, map_location=dispositivo))
    return modelo.to(dispositivo).eval(), dispositivo


def executar_avaliacao(
    data_dir="./data",
    model_path="best_model.pth",
    output_dir="outputs",
    batch_size=32,
    device=None,
    show_plots=False,
    **kwargs_modelo,
):
    _, carregador_val = criar_carregadores(diretorio=data_dir, tam_lote=batch_size)
    modelo, dispositivo = carregar_modelo(caminho_modelo=model_path, device=device, **kwargs_modelo)

    predicoes, verdadeiros, probabilidades = [], [], []
    with torch.no_grad():
        for imagens, etiquetas in carregador_val:
            saida = modelo(imagens.to(dispositivo))
            probs = torch.softmax(saida, dim=1)

            predicoes.extend(probs.argmax(dim=1).cpu().numpy())
            verdadeiros.extend(etiquetas.numpy())
            probabilidades.extend(probs.cpu().numpy())

    pasta_saida = Path(output_dir)
    pasta_saida.mkdir(parents=True, exist_ok=True)

    print("\nRelatorio de classificacao:\n")
    print(
        classification_report(
            verdadeiros,
            predicoes,
            labels=list(range(len(ROTULOS))),
            target_names=ROTULOS,
            zero_division=0,
        )
    )

    cm = confusion_matrix(verdadeiros, predicoes, labels=list(range(len(ROTULOS))))
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=ROTULOS,
        yticklabels=ROTULOS,
    )
    plt.title("Matriz de Confusao")
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.tight_layout()
    caminho_cm = pasta_saida / "confusion_matrix.png"
    plt.savefig(caminho_cm)
    if show_plots:
        plt.show()
    plt.close()

    probs_array = np.array(probabilidades)
    gabarito = np.eye(len(ROTULOS))[verdadeiros]
    caminho_roc = pasta_saida / "roc_curves.png"

    try:
        auc = roc_auc_score(gabarito, probs_array, multi_class="ovr")
        print(f"Macro ROC-AUC: {auc:.4f}")

        plt.figure(figsize=(7, 6))
        for i, nome in enumerate(ROTULOS):
            fpr, tpr, _ = roc_curve(gabarito[:, i], probs_array[:, i])
            plt.plot(fpr, tpr, label=nome)

        plt.title("Curvas ROC por Classe")
        plt.xlabel("Taxa de Falso Positivo")
        plt.ylabel("Taxa de Verdadeiro Positivo")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(caminho_roc)
        if show_plots:
            plt.show()
        plt.close()
    except ValueError as e:
        print(f"ROC-AUC nao calculado: {e}")

    return {"confusion_matrix": str(caminho_cm), "roc_curves": str(caminho_roc)}


if __name__ == "__main__":
    executar_avaliacao()
