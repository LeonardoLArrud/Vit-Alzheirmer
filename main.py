from avaliar import executar_avaliacao
from converter_adni import converter_dicom, processar_layout_adni
from explicabilidade import analisar_imagem_validacao
from otimizacao_bayesiana import otimizar_hiperparametros
from treinar import executar_treinamento


CONFIGURACAO = {
    "data_dir": "./data",
    "model_path": "best_model.pth",
    "output_dir": "outputs",
    "batch_size": 32,
    "device": None,
    "epochs": 30,
    "lr": 3e-4,
    "img_size": 224,
    "patch_size": 16,
    "embed_dim": 768,
    "depth": 6,
    "num_heads": 8,
    "mlp_ratio": 4.0,
    "dropout": 0.1,
}


CONFIG_DICOM = {
    "ativar": False,
    "input_dir": "./dicom",
    "output_dir": "./jpg",
    "prefix": "MRI_",
}


CONFIG_ADNI = {
    "ativar": False,
    "dataset_root": "./Dataset",
}


CONFIG_BUSCA = {
    "ativar": False,
    "init_points": 3,
    "n_iter": 7,
    "epochs": 10,
}


def _parametros_arquitetura():
    chaves = ["img_size", "patch_size", "embed_dim", "depth", "num_heads", "mlp_ratio", "dropout"]
    return {k: CONFIGURACAO[k] for k in chaves}


def _etapa_conversao():
    if CONFIG_ADNI["ativar"]:
        processar_layout_adni(CONFIG_ADNI["dataset_root"])
        return
    if CONFIG_DICOM["ativar"]:
        converter_dicom(
            CONFIG_DICOM["input_dir"],
            CONFIG_DICOM["output_dir"],
            CONFIG_DICOM["prefix"],
        )


def _etapa_busca():
    if not CONFIG_BUSCA["ativar"]:
        return
    otimizar_hiperparametros(
        data_dir=CONFIGURACAO["data_dir"],
        device=CONFIGURACAO["device"],
        init_points=CONFIG_BUSCA["init_points"],
        n_iter=CONFIG_BUSCA["n_iter"],
        epochs=CONFIG_BUSCA["epochs"],
    )


def _etapa_treinamento():
    executar_treinamento(
        data_dir=CONFIGURACAO["data_dir"],
        epochs=CONFIGURACAO["epochs"],
        lr=CONFIGURACAO["lr"],
        batch_size=CONFIGURACAO["batch_size"],
        device=CONFIGURACAO["device"],
        save_path=CONFIGURACAO["model_path"],
        **_parametros_arquitetura(),
    )


def _etapa_avaliacao():
    executar_avaliacao(
        data_dir=CONFIGURACAO["data_dir"],
        model_path=CONFIGURACAO["model_path"],
        output_dir=CONFIGURACAO["output_dir"],
        batch_size=CONFIGURACAO["batch_size"],
        device=CONFIGURACAO["device"],
        **_parametros_arquitetura(),
    )


def _etapa_explicabilidade():
    analisar_imagem_validacao(
        data_dir=CONFIGURACAO["data_dir"],
        model_path=CONFIGURACAO["model_path"],
        output_path=f"{CONFIGURACAO['output_dir']}/attention_overlay.png",
        batch_size=1,
        device=CONFIGURACAO["device"],
        **_parametros_arquitetura(),
    )


def main():
    print("1/5 Conversao DICOM")
    _etapa_conversao()

    print("2/5 Busca de hiperparametros")
    _etapa_busca()

    print("3/5 Treinamento")
    _etapa_treinamento()

    print("4/5 Avaliacao")
    _etapa_avaliacao()

    print("5/5 Mapa de atencao")
    _etapa_explicabilidade()

    print("Pipeline concluido.")


if __name__ == "__main__":
    main()
