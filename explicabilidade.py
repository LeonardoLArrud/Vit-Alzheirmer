from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from avaliar import carregar_modelo
from preparar_dados import criar_carregadores


def extrair_mapa_atencao(tensor_imagem, modelo, indice_camada=-1, dispositivo=None):
    dispositivo = dispositivo or next(modelo.parameters()).device
    entrada = tensor_imagem.unsqueeze(0).to(dispositivo)

    modelo.eval()
    with torch.no_grad():
        tokens = modelo.embedding(entrada)
        camada_alvo = indice_camada if indice_camada >= 0 else len(modelo.encoder) + indice_camada

        for i, bloco in enumerate(modelo.encoder):
            tokens = bloco(tokens)
            if i == camada_alvo:
                break

        pesos = modelo.encoder[camada_alvo].atencao.pesos_atencao
        if pesos is None:
            raise RuntimeError("Pesos de atencao nao foram registrados.")

        return pesos.mean(dim=1).mean(dim=1).squeeze(0).cpu()


def sobrepor_mapa(tensor_imagem, mapa_atencao, destino="outputs/attention_overlay.png"):
    lado = int(np.sqrt(mapa_atencao.shape[0]))
    grade = mapa_atencao.reshape(lado, lado).numpy()
    grade = (grade - grade.min()) / (grade.ptp() + 1e-8)

    mascara_pil = Image.fromarray(np.uint8(grade * 255)).resize((224, 224), Image.BILINEAR)
    mascara = np.array(mascara_pil) / 255.0

    img = tensor_imagem.permute(1, 2, 0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

    mapa_cores = plt.get_cmap("jet")(mascara)[..., :3]
    composicao = 0.55 * img + 0.45 * mapa_cores

    caminho = Path(destino)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.imshow(np.clip(composicao, 0, 1))
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(caminho, bbox_inches="tight", pad_inches=0)
    plt.close()
    return str(caminho)


def analisar_imagem_validacao(
    data_dir="./data",
    model_path="best_model.pth",
    output_path="outputs/attention_overlay.png",
    batch_size=1,
    layer_id=-1,
    device=None,
    **kwargs_modelo,
):
    modelo, dispositivo = carregar_modelo(caminho_modelo=model_path, device=device, **kwargs_modelo)
    _, carregador_val = criar_carregadores(diretorio=data_dir, tam_lote=batch_size)
    imagens, _ = next(iter(carregador_val))
    tensor_imagem = imagens[0]

    mapa = extrair_mapa_atencao(tensor_imagem, modelo, indice_camada=layer_id, dispositivo=dispositivo)
    destino = sobrepor_mapa(tensor_imagem, mapa, destino=output_path)
    print(f"Mapa de atencao salvo em: {destino}")
    return destino


if __name__ == "__main__":
    analisar_imagem_validacao()
