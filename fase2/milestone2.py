import importlib.util
import numpy as np
import pandas as pd
import chromadb
import pytrec_eval
import torch
from pathlib import Path
from tqdm import tqdm
from datasets import Dataset

from peft import LoraConfig, TaskType, get_peft_model

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

#Function equal to the one in milestone one
def evaluation_pytrec(results, qrels):
    run_pytrec = {}

    for qid, docno, score in zip(
        results["qid"],
        results["docno"],
        results["score"]
    ):
        qid = str(qid)
        docno = str(docno)
        score = float(score)

        if qid not in run_pytrec:
            run_pytrec[qid] = {}

        run_pytrec[qid][docno] = score

    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels,
        {'ndcg_cut_5', 'ndcg_cut_10', 'map', 'recall_100'}
    )

    evaluation_results = evaluator.evaluate(run_pytrec)

    metrics = {
        'NDCG@5': np.mean([q['ndcg_cut_5'] for q in evaluation_results.values()]),
        'NDCG@10': np.mean([q['ndcg_cut_10'] for q in evaluation_results.values()]),
        'MAP': np.mean([q['map'] for q in evaluation_results.values()]),
        'Recall@100': np.mean([q['recall_100'] for q in evaluation_results.values()])
    }

    run_top10 = {
        qid: dict(sorted(docs.items(), key=lambda item: item[1], reverse=True)[:10])
        for qid, docs in run_pytrec.items()
    }

    mrr_evaluator = pytrec_eval.RelevanceEvaluator(qrels, {'recip_rank'})
    mrr_results = mrr_evaluator.evaluate(run_top10)

    metrics['MRR@10'] = np.mean([
        q['recip_rank'] for q in mrr_results.values()
    ])

    return metrics

#--------------
#Configurações
#--------------
SCRIPT_DIR = Path(__file__).resolve().parent

ZERO_SHOT_VECTORS_PATH = SCRIPT_DIR / "zero_shot_document_vectors.npy"
CHROMA_PATH = SCRIPT_DIR / "chroma_db"

LORA_VECTORS_PATH = SCRIPT_DIR / "lora_document_vectors.npy"
LORA_MODEL_PATH = SCRIPT_DIR / "bi_encoder_lora"

CROSS_ENCODER_PATH = SCRIPT_DIR / "cross_encoder"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"

PROJECT_FILE = Path(__file__).resolve().parent / "../fase1/milestone1.py"
assert PROJECT_FILE.exists(), f"Falta {PROJECT_FILE}"


# Carregar dados da milestone 1
def load_previous_data():
    
    spec = importlib.util.spec_from_file_location("milestone1", PROJECT_FILE)

    proj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proj)

    corpusDataframe = proj.corpusDataframe
    trainQueriesDataframe = proj.trainQueriesDataframe
    testQueriesDataframe = proj.testQueriesDataframe
    trainQrels = proj.trainQrels
    testQrels = proj.testQrels
    trainBm25Results = proj.trainResults
    testsBm25Results = proj.testResults
    
    return corpusDataframe,trainQueriesDataframe, testQueriesDataframe, trainQrels, testQrels,trainBm25Results, testsBm25Results

#Carregar o Bi-encoder e criar os vetores 
def bi_encoder(documents, model, vectors_path):

    if vectors_path.exists():
        documentVectors = np.load(vectors_path)

        if len(documentVectors) != len(documents):
            raise ValueError("Vetores existentes não correspondem aos documentos")

    else:
        documentVectors = model.encode(documents, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
        np.save(vectors_path, documentVectors)

    print("Vetores carregados/criados!")
    return documentVectors

# Criar índice vetorial com ChromaDB
def create_index(documents, document_ids, document_vectors, collection_name):
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    collection = client.get_or_create_collection(name=collection_name, configuration={"hnsw": {"space": "cosine"}})

    if collection.count() == 0:
        BATCH_SIZE = 5000 #Limitar o números de decumentos por vez, para evitar o limite máximo da função

        for start in range(0, len(documents), BATCH_SIZE):
            end = start + BATCH_SIZE

            collection.add(
                ids=document_ids[start:end],
                documents=documents[start:end],
                embeddings=document_vectors[start:end].astype(np.float32).tolist()
            )

    print("Indice vetorial criado para %d documentos:", collection.count())
    return collection

#Dense retrieval
def dense_retrieval(queries, collection, model):

    dense_results = []
    
    for _, row in queries.iterrows():
        queryId = str(row["qid"])
        queryText = str(row["query"])

        # Transformar as queries num vetor
        queryVector = model.encode(queryText, normalize_embeddings=True, convert_to_numpy=True)

        search_results = collection.query(query_embeddings=[queryVector.astype(np.float32).tolist()], n_results=100,include=["distances"])

        documentIds = search_results["ids"][0]
        distances = search_results["distances"][0]

        for docId, distance in zip(documentIds, distances):
            dense_results.append({
                "qid": queryId,
                "docno": str(docId),
                "score": 1 - float(distance)
            })

    return pd.DataFrame(dense_results)

#Criar os pares para o Lora
def create_lora_pairs(corpus, trainQueries, trainQrels):
    corpusLookup = dict(zip(corpus["docno"].astype(str),corpus["text"].astype(str)))
    queryLookup = dict(zip(trainQueries["qid"].astype(str),trainQueries["query"].astype(str)))

    trainPairs = []

    for qid, relevantDocs in trainQrels.items():

        qid = str(qid)
        if qid not in queryLookup:
            continue

        query_text = queryLookup[qid]

        for docno, relevance in relevantDocs.items():

            docno = str(docno)
            if float(relevance) > 0 and docno in corpusLookup:

                trainPairs.append({
                    "anchor": query_text,
                    "positive": corpusLookup[docno]
                })

    print("%d Pares de treino criados", len(trainPairs))
    return trainPairs

#Lora adapter (AI generated)
def Lora_adapter():

    model_lora = SentenceTransformer(MODEL_NAME)

    lora_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        inference_mode=False
    )

    model_lora.add_adapter(lora_config)

    print("LoRA adapter adicionado")

    return model_lora

#Treinar o modelo (AI assisted)
def train_lora(trainPairs):

    train_dataset = Dataset.from_list(trainPairs)
    model_lora = Lora_adapter()

    # Define the loss function
    train_loss = losses.MultipleNegativesRankingLoss(model_lora)

    # Configure training
    training_args = SentenceTransformerTrainingArguments(
        output_dir="./bi_encoder_lora_checkpoints",
        num_train_epochs=2,
        per_device_train_batch_size=16,
        learning_rate=2e-4,
        warmup_ratio=0.1,
        logging_steps=50,
        save_strategy="epoch"
    )

    # Create the trainer
    trainer = SentenceTransformerTrainer(
        model=model_lora,
        args=training_args,
        train_dataset=train_dataset,
        loss=train_loss
    )

    trainer.train()
    model_lora.save("./bi_encoder_lora")

    print("Treino do Lora completo")

    return model_lora

# Busca hibrida
def reciprocal_rank_fusion(bm25_results, dense_results, k=60):

    rrf_scores = {}

    for results in [bm25_results, dense_results]:

        for _, row in results.iterrows():

            qid = str(row["qid"])
            docno = str(row["docno"])

            if qid not in rrf_scores:
                rrf_scores[qid] = {}

            if docno not in rrf_scores[qid]:
                rrf_scores[qid][docno] = 0.0

    # Calcular o rank do bm25
    for qid, group in bm25_results.groupby("qid"):

        group = group.sort_values(
            "score",
            ascending=False
        ).drop_duplicates(subset="docno")

        for rank, (_, row) in enumerate(
            group.iterrows(),
            start=1
        ):

            docno = str(row["docno"])

            rrf_scores[str(qid)][docno] += (
                1 / (k + rank)
            )

    # Calcular o rank da dense retrieval
    for qid, group in dense_results.groupby("qid"):

        group = group.sort_values(
            "score",
            ascending=False
        ).drop_duplicates(subset="docno")

        for rank, (_, row) in enumerate(
            group.iterrows(),
            start=1
        ):

            docno = str(row["docno"])

            rrf_scores[str(qid)][docno] += (
                1 / (k + rank)
            )

    # Criar a Dataframe dos resultados finais
    fused_results = []

    for qid, documents in rrf_scores.items():

        for docno, score in documents.items():

            fused_results.append({
                "qid": qid,
                "docno": docno,
                "score": score
            })

    fused_results = pd.DataFrame(fused_results)

    fused_results = fused_results.sort_values(
        ["qid", "score"],
        ascending=[True, False]
    ).reset_index(drop=True)

    return fused_results

#Criar os pares para treinar o cross-encoder
def create_cross_encoder_pairs(corpus, trainQueries, trainQrels, trainBm25Results):

    corpusLookup = dict(zip(corpus["docno"].astype(str),corpus["text"].astype(str)))
    queryLookup = dict(zip(trainQueries["qid"].astype(str),trainQueries["query"].astype(str)))

    trainPairs = []

    for qid, query_text in queryLookup.items():

        relevantDocs = trainQrels.get(qid, {})
        for docno, relevance in relevantDocs.items():

            docno = str(docno)
            if float(relevance) > 0 and docno in corpusLookup:

                trainPairs.append({
                    "query": query_text,
                    "passage": corpusLookup[docno],
                    "label": 1
                })

        candidates = trainBm25Results[trainBm25Results["qid"].astype(str) == qid]

        negativeCount = 0

        for _, row in candidates.iterrows():

            docno = str(row["docno"])
            if docno in corpusLookup and float(relevantDocs.get(docno, 0)) == 0:

                trainPairs.append({
                    "query": query_text,
                    "passage": corpusLookup[docno],
                    "label": 0
                })

                negativeCount += 1

            if negativeCount == 5:
                break

    print("%d de pares de treino criados", len(trainPairs))

    return trainPairs

#Crate cross-encoder (AI Assisted)
def create_cross_encoder():

    tokenizer = AutoTokenizer.from_pretrained(CROSS_ENCODER_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(CROSS_ENCODER_NAME,num_labels=2)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        modules_to_save=["classifier"]
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer

#Trainer o cross-encoder (AI generated)
def train_cross_encoder(cross_encoder_pairs):

    model, tokenizer = create_cross_encoder()

    dataset = Dataset.from_list(cross_encoder_pairs)

    def tokenize_function(examples):
        return tokenizer(
            examples["query"],
            examples["passage"],
            truncation=True,
            padding="max_length",
            max_length=128
        )

    tokenized_dataset = dataset.map(tokenize_function,batched=True)

    tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
    tokenized_dataset = tokenized_dataset.remove_columns(["query", "passage"])

    tokenized_dataset.set_format("torch")

    training_args = TrainingArguments(
        output_dir="./cross_encoder_checkpoints",
        num_train_epochs=1,
        per_device_train_batch_size=8,
        learning_rate=2e-4,
        logging_steps=50,
        save_strategy="epoch",
        report_to="none",
        dataloader_pin_memory=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset
    )

    trainer.train()

    model.save_pretrained(CROSS_ENCODER_PATH)
    tokenizer.save_pretrained(CROSS_ENCODER_PATH)

    print("Treino do Cross-Encoder completo")

    return model, tokenizer

#Rerank com o cross-encoder (AI Assisted)
def cross_encoder_reranking(corpus, queries, rrf_results,model,tokenizer):

    queryLookup = dict(zip(queries["qid"].astype(str),queries["query"].astype(str)))
    corpusLookup = dict(zip(corpus["docno"].astype(str),corpus["text"].astype(str)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    reranked_results = []

    #Usaamos o tqdm para conseguir ver o progresso do for-loop
    for qid, group in tqdm(
        rrf_results.groupby("qid"),
        total=rrf_results["qid"].nunique(),
        desc="Cross-Encoder Reranking"
    ):

        qid = str(qid)
        query_text = queryLookup[qid]

        group = group.sort_values("score", ascending=False).head(50)

        docnos = []
        passages = []
        for docno in group["docno"].astype(str):
            if docno in corpusLookup:
                docnos.append(docno)
                passages.append(corpusLookup[docno])

        if not passages:
            continue

        inputs = tokenizer(
            [query_text] * len(passages),
            passages,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)
            scores = torch.softmax(outputs.logits, dim=1)[:, 1]

        for docno, score in zip(docnos, scores.cpu().numpy()):
            reranked_results.append({
                "qid": qid,
                "docno": docno,
                "score": float(score)
            })

    results = pd.DataFrame(reranked_results)

    return results.sort_values(
        ["qid", "score"],
        ascending=[True, False]
    ).reset_index(drop=True)

#------
# Main
#------
def main():

    corpusDataframe, trainQueriesDataframe, testQueriesDataframe, trainQrels, testQrels, trainBm25Results, test_bm25_results = load_previous_data()

    documents = corpusDataframe["text"].astype(str).tolist()
    document_ids = corpusDataframe["docno"].astype(str).tolist()

    #Zero-shot
    print("\n--- ZERO-SHOT EVALUATION ---")
    model = SentenceTransformer(MODEL_NAME)

    documentVectors = bi_encoder(documents, model, ZERO_SHOT_VECTORS_PATH)
    collection = create_index(documents,document_ids,documentVectors,collection_name="zeroshot_document_collection")

    zero_shot_results = dense_retrieval(testQueriesDataframe,collection,model)

    zero_shot_metrics = evaluation_pytrec(zero_shot_results, testQrels)

    print("\n" + "="*50)
    print(" TABELA DE RESULTADOS DA MILESTONE 2 (Zero-shot)")
    print("="*50)
    for metric, score in zero_shot_metrics.items():
        print(f" {metric:<15}: {score:.4f}")
    print("="*50)


    #Com LORA fine-tunning
    print("\n--- LORA EVALUATION ---")

    if LORA_MODEL_PATH.exists():
        print("Loading previously trained LoRA model...")
        model_lora = SentenceTransformer(str(LORA_MODEL_PATH))

    else:
        trainPairs = create_lora_pairs(corpusDataframe, trainQueriesDataframe,trainQrels)
        model_lora = train_lora(trainPairs)

    documentVectors_lora = bi_encoder(documents, model_lora,LORA_VECTORS_PATH)

    collection_lora = create_index(documents,document_ids,documentVectors_lora,collection_name="lora_document_collection")

    lora_results = dense_retrieval(testQueriesDataframe,collection_lora,model_lora)

    lora_metrics = evaluation_pytrec(lora_results,testQrels)

    print("\n" + "="*50)
    print(" TABELA DE RESULTADOS DA MILESTONE 2 (Lora)")
    print("="*50)
    for metric, score in lora_metrics.items():
        print(f" {metric:<15}: {score:.4f}")
    print("="*50)

    #Busca hibrida
    print("\n--- HYBRID SEARCH EVALUATION ---")

    rrf_results = reciprocal_rank_fusion(test_bm25_results,lora_results,k=60)

    rrf_metrics = evaluation_pytrec(rrf_results,testQrels)

    print("\n" + "="*50)
    print(" TABELA DE RESULTADOS DA MILESTONE 2 (RRF)")
    print("="*50)
    for metric, score in rrf_metrics.items():
        print(f" {metric:<15}: {score:.4f}")
    print("="*50)

    #Cross-encoder
    print("\n--- CROSS-ENCODER EVALUATION ---")

    if CROSS_ENCODER_PATH.exists():
        print("Loading previously trained cross-encoder...")
        tokenizer_cross = AutoTokenizer.from_pretrained(CROSS_ENCODER_PATH)
        model_cross = AutoModelForSequenceClassification.from_pretrained(
            CROSS_ENCODER_PATH
        )

    else:
        cross_encoder_pairs = create_cross_encoder_pairs(corpusDataframe,trainQueriesDataframe,trainQrels,trainBm25Results)
        model_cross, tokenizer_cross = train_cross_encoder(cross_encoder_pairs)

    cross_encoder_results = cross_encoder_reranking(corpusDataframe,testQueriesDataframe,rrf_results,model_cross,tokenizer_cross)

    cross_encoder_metrics = evaluation_pytrec(cross_encoder_results,testQrels)

    print("\n" + "="*50)
    print(" CROSS-ENCODER RESULTS")
    print("="*50)

    for metric, score in cross_encoder_metrics.items():
        print(f" {metric:<15}: {score:.4f}")

    print("="*50)

if __name__ == "__main__":
    main()