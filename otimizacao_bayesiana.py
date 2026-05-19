import warnings

from treinar import executar_treinamento


warnings.filterwarnings("ignore")


def criar_objetivo(data_dir="./data", device=None, epochs=10):
    def funcao_objetivo(lr, depth, mlp_ratio):
        try:
            return executar_treinamento(
                data_dir=data_dir,
                epochs=epochs,
                lr=float(lr),
                batch_size=32,
                device=device,
                depth=int(depth),
                mlp_ratio=float(mlp_ratio),
                save_path="outputs/bayes_best_model.pth",
                return_val_acc=True,
            )
        except Exception as e:
            print(f"Falha na iteracao: {e}")
            return 0.0

    return funcao_objetivo


def otimizar_hiperparametros(
    data_dir="./data",
    device=None,
    init_points=3,
    n_iter=7,
    epochs=10,
):
    from bayes_opt import BayesianOptimization

    espaco = {
        "lr": (1e-5, 5e-4),
        "depth": (4, 12),
        "mlp_ratio": (2.0, 6.0),
    }
    buscador = BayesianOptimization(
        f=criar_objetivo(data_dir=data_dir, device=device, epochs=epochs),
        pbounds=espaco,
        random_state=42,
        verbose=2,
    )

    print("Iniciando busca bayesiana de hiperparametros...")
    buscador.maximize(init_points=init_points, n_iter=n_iter)
    print("\nMelhor configuracao encontrada:")
    print(buscador.max)
    return buscador.max


if __name__ == "__main__":
    otimizar_hiperparametros()
