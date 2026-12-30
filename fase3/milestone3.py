import importlib.util
import os
import time
import gc
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset
import torch
import pandas as pd
import psutil
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# Configuration
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"

TOP_K_RESULTS = 5
MAX_NEW_TOKENS = 48

TEST_LIMIT = 3

PROJECT_FILE = Path(__file__).resolve().parent /  "../fase2/milestone2.py"

assert PROJECT_FILE.exists(), f"Falta {PROJECT_FILE}"

# Optimização da CPU (AI suggested)
CPU_THREADS = min(4, os.cpu_count() or 2)
torch.set_num_threads(CPU_THREADS)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
DEVICE = "cpu"
process = psutil.Process(os.getpid())

# Medição da memória
def measure_ram():
    memory = process.memory_info().rss
    return memory / (1024 ** 3)

# Carregar dados da mailstone anterior
def load_previous_data():

    spec = importlib.util.spec_from_file_location("milestone2", PROJECT_FILE)
    proj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proj)

    (
        corpusDataframe,
        testQueriesDataframe,
        cross_results
    ) = proj.main()

    return corpusDataframe, testQueriesDataframe, cross_results

# Juntar as respostas reais ás 100 queries de teste
def prepare_test_queries(testQueriesDataframe):

    pubmedqa = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")

    answers = {
        str(item["pubid"]): item["long_answer"]
        for item in pubmedqa
    }

    testQueriesDataframe = testQueriesDataframe.copy()
    testQueriesDataframe["qid"] = (testQueriesDataframe["qid"].astype(str))
    testQueriesDataframe["answer"] = (testQueriesDataframe["qid"].map(answers))

    return testQueriesDataframe

# Inicializar o modelo
def initialize_model():

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("\nConfiguring 4-bit quantization...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant=True
    )

    print("\nLoading quantized model on CPU...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        device_map={"": "cpu"},
        torch_dtype=torch.float32,
        trust_remote_code=False,
        attn_implementation="eager"
    )

    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = True

    print("\nModel loaded successfully!")

    return model, tokenizer

#Medição de parametros
def measure_parameters(model):

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "trainable_percentage": (
            100 * trainable_params / total_params
            if total_params else 0
        )
    }

# Usar o modelo para gerar uma resposta
def generate_answer(model, tokenizer, context, question):

    messages = [{
            "role": "system",
            "content": (
                "Answer exclusively using the provided context. "
                "If the context does not contain enough information, "
                "say that there is insufficient information."
            )
        }, {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\n"
                f"Question:\n{question}"
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")

    # #AI suggested because of limiting hardware 
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    start_time = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000

    input_size = inputs["input_ids"].shape[1]
    answer = tokenizer.decode(outputs[0][input_size:], skip_special_tokens=True)

    return answer.strip(), latency_ms

#Usar o modelo para responder ás perguntas com base no cross-encoder da milstone passada
def test_model(model, tokenizer, corpus, testQueries, cross_encoder_results):

    corpus_lookup = (
        corpus.drop_duplicates("docno")
        .assign(docno=lambda df: df["docno"].astype(str))
        .set_index("docno")["text"]
        .to_dict()
    )
    cross_encoder_lookup = {}

    temp_results = cross_encoder_results.copy()
    temp_results["qid"] = (temp_results["qid"].astype(str))

    for qid, group in temp_results.groupby("qid", sort=False):
        cross_encoder_lookup[qid] = group.nlargest(TOP_K_RESULTS, "score")

    test_subset = testQueries.head(TEST_LIMIT)

    generated_answers = []
    for _, query in tqdm(
        test_subset.iterrows(),
        total=len(test_subset),
        desc="Generating answers"
    ):

        qid = str(query["qid"])
        question = query["query"]

        results = cross_encoder_lookup.get(qid)
        if results is None or results.empty:
            print(f"No retrieval results for query {qid}")
            continue

        retrieved_documents = [
            corpus_lookup[str(docno)]
            for docno in results["docno"]
            if str(docno) in corpus_lookup
        ]

        if not retrieved_documents:
            print(f"No documents retrieved for query {qid}")
            continue

        retrieved_documents = [
            tokenizer.decode(
                tokenizer(
                    document,
                    truncation=True,
                    max_length=64,
                    add_special_tokens=False
                )["input_ids"],
                skip_special_tokens=True
            )
            for document in retrieved_documents
        ]

        context = "\n\n".join(retrieved_documents)

        answer, latency_ms = generate_answer(model, tokenizer, context, question)

        generated_answers.append({
            "qid": qid,
            "question": question,
            "context": retrieved_documents,
            "answer": answer,
            "latency_ms": latency_ms
        })

    return pd.DataFrame(generated_answers)

# Avaliação do modelo
def evaluate(generatedAnswers, testQueriesDataframe, tokenizer):

    ground_truths = dict(
        zip(testQueriesDataframe["qid"].astype(str), testQueriesDataframe["answer"])
    )

    results = []
    for _, row in generatedAnswers.iterrows():

        reference = ground_truths.get(str(row.qid))
        if reference is None or pd.isna(reference):
            continue

        question_tokens = set(tokenizer.encode(str(row.question), add_special_tokens=False))
        answer_tokens = set(tokenizer.encode(str(row.answer), add_special_tokens=False))

        context_value = row.context
        if isinstance(context_value, list):
            context_value = " ".join(
                str(c) for c in context_value
            )

        context_tokens = set(tokenizer.encode(str(context_value), add_special_tokens=False))

        faithfulness = (
            len(answer_tokens & context_tokens) / len(answer_tokens)
            if answer_tokens else 0
        )

        answer_relevancy = (
            len(answer_tokens & question_tokens) / len(question_tokens)
            if question_tokens else 0
        )

        context_precision = (
            len(context_tokens & (question_tokens | answer_tokens)) / len(context_tokens)
            if context_tokens else 0
        )

        results.append({
            "qid": row.qid,
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "context_precision": context_precision
        })

    return pd.DataFrame(results)

# Estudo da ablação computacional
def computational_ablation(model, testAnswers, ram_before_model):

    parameter_stats = measure_parameters(model)
    ram_after_model = measure_ram()

    average_latency = (
        testAnswers["latency_ms"].mean()
        if not testAnswers.empty else 0
    )

    max_latency = (
        testAnswers["latency_ms"].max()
        if not testAnswers.empty else 0
    )

    ram_after_inference = measure_ram()

    results = {
        "Model": MODEL_NAME,
        "Quantization": "4-bit NF4",
        "Device": DEVICE,
        "VRAM_GB": "N/A (CPU only)",
        "RAM_Before_Model_GB": round(ram_before_model, 3),
        "RAM_After_Model_GB": round(ram_after_model, 3),
        "RAM_After_Inference_GB": round(ram_after_inference, 3),
        "Average_Latency_ms": round(average_latency, 2),
        "Maximum_Latency_ms": round(max_latency, 2),
        "Total_Parameters": parameter_stats["total_parameters"],
        "Trainable_Parameters": parameter_stats["trainable_parameters"],
        "Trainable_Percentage": round(parameter_stats["trainable_percentage"], 4)
    }

    return pd.DataFrame([results])

# Main
def main():

    print("\n")
    print("=" * 55)
    print(" MILESTONE 3 - RAG EVALUATION ")
    print("=" * 55)

    ram_before_model = measure_ram()

    print(f"\nInitial RAM usage: {ram_before_model:.3f} GB")

    print("\nLOADING MILESTONE 2 DATA")
    corpusDataframe, testQueriesDataframe, test_cross_encoder_results = load_previous_data()

    print("\nINITIALIZING MODEL")
    model, tokenizer = initialize_model()

    print("\nPREPARING TEST QUERIES")
    testQueriesDataframe = prepare_test_queries(testQueriesDataframe)

    print("\nTESTING MODEL")
    testAnswers = test_model(model, tokenizer, corpusDataframe, testQueriesDataframe, test_cross_encoder_results)

    print("\nEXAMPLES OF GENERATED ANSWERS")
    if not testAnswers.empty:
        print(testAnswers[["question", "answer", "latency_ms"]].to_string(index=False))

    print("\nEVALUATING GENERATION")
    results = evaluate(testAnswers, testQueriesDataframe, tokenizer)

    if not results.empty:
        average = results[["faithfulness", "answer_relevancy", "context_precision"]].mean()
        print("\n" + "=" * 50)
        print(" GENERATION EVALUATION ")
        print("=" * 50)
        for metric, score in average.items():
            print(f"{metric:<25}: {score:.4f}")

    print("\nCOMPUTATIONAL ABLATION STUDY")
    ablation_results = computational_ablation(model, testAnswers, ram_before_model)
    print("\n" + "=" * 55)
    print(" COMPUTATIONAL RESULTS ")
    print("=" * 55)
    print(ablation_results.to_string(index=False))

    ablation_results.to_csv("ablation_results.csv",index=False)
    testAnswers.to_csv("inference_latency.csv", index=False)
    results.to_csv("rag_evaluation.csv", index=False)

    print("\nResults saved successfully!")
    
    # Release resources (AI suggested)
    del model
    gc.collect()
    print("\nExecution completed!")

if __name__ == "__main__":

    main()