# DA-ViT para classificacao de Alzheimer

Pipeline em Python para treinar, avaliar e visualizar um modelo DA-ViT ( Deformable Multi-Head Self-Attention Vision Transformer model) em imagens de MRI, base de dados ADNI.

## Estrutura

- `main.py`: entrada unica do fluxo em ordem.
- `preparar_dados.py`: leitura das imagens e `DataLoader`.
- `modelo_da_vit.py`: modelo DA-ViT.
- `embeddings_patches.py`: divisao da imagem em patches.
- `atencao_deformavel.py`: atencao multi-head com offsets aprendiveis.
- `treinar.py`: treino e salvamento do melhor modelo.
- `avaliar.py`: metricas, matriz de confusao e ROC.
- `otimizacao_bayesiana.py`: busca bayesiana de hiperparametros.
- `explicabilidade.py`: mapa de atencao.
- `converter_adni.py`: conversao DICOM para JPEG.

## Dados

A pasta de dados deve ter uma subpasta por classe:

```text
data/
  NonDemented/
  VeryMildDemented/
  MildDemented/
  ModerateDemented/
```

## Uso

Edite as configuracoes no topo de `main.py` e rode:

O fluxo executa nesta ordem:

1. Conversao DICOM opcional.
2. Otimizacao bayesiana opcional.
3. Treino.
4. Avaliacao.
5. Mapa de atencao.

## Saidas

- `best_model.pth`: melhor checkpoint.
- `outputs/confusion_matrix.png`: matriz de confusao.
- `outputs/roc_curves.png`: curvas ROC.
- `outputs/attention_overlay.png`: mapa de atencao.
