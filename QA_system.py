"""
Document Question Answering Pipeline
Reads question-document pairs from JSON,
chunks documents,
runs a QA model over every chunk,
picks the best answer, and 
Writes the predictions to output JSON file.
"""
import json
import re
from transformers import pipeline

# Configuration

MODEL_NAME = "deepset/roberta-base-squad2"
CHUNK_SIZE = 300
OVERLAP = 100
MAX_LEN = 80
INPUT_FILE = "input.json"
OUTPUT_FILE = "output.json"



def load_input(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# sentence level chunking
def split_into_sentences(text):
    """
    split a block of text into individual sentences (on . , ? !).
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    
    return [s.strip() for s in sentences if s.strip()]


def chunk_document(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """
    Split a long document into overlapping chunks using sentence boundaries.
    Each chunk stays under chunk_size words, with overlap words carried over
    from the end of previous chunk
    
    """
    
    sentences = split_into_sentences(text)
    chunks = [] #completed chunks
    current = [] #sentences in the chunk being built
    word_count = 0  #running word count for the current chunk

    for sentence in sentences:
        
        sentence_words = len(sentence.split())
        
        if word_count + sentence_words > chunk_size and current:
            chunks.append(" ".join(current))
            
            # carry continuous sentences into the next chuck for overlap
            overlap_sentences = []
            overlap_words     = 0
            for s in reversed(current):
                s_words = len(s.split())
                if overlap_words + s_words <= overlap:
                    overlap_sentences.insert(0, s)
                    overlap_words += s_words
                else:
                    break
            
            current    = overlap_sentences
            word_count = overlap_words
            
        current.append(sentence)
        word_count += sentence_words

    if current:
        chunks.append(" ".join(current))

    return chunks


# POST-PROCESSING 

def extend_span_forward(answer, context):
    """
    Try to extend a truncated answer by grabbing capitalized words after
    """
    
    idx = context.find(answer)
    if idx == -1:
        return answer

    end_idx    = idx + len(answer)
    after_text = context[end_idx:end_idx + 50] 

    # take up to 2 captialised words( and optional comma) immediately after answer
    extension = re.match(
        r'^([,]?\s+[A-Z][a-zA-Z]+(\s+[A-Z][a-zA-Z]+)?)',
        after_text
    )
    if not extension:
        return answer

    candidate = (answer + extension.group(0)).strip()

    # Condition to not to cross sentece boundaries or add more than 3 words
    if re.search(r'[.!?]', extension.group(0)):
        return answer
    if len(candidate.split()) > len(answer.split()) + 3:
        return answer

    return candidate

#strip articles like the,a,an
def strip_leading_article(answer):
    stripped = re.sub(r'^(the|a|an)\s+', '', answer, flags=re.IGNORECASE)
    return stripped.strip() if stripped.strip() else answer


#  Answer Selection

def select_best_answer(candidates):
    """
    Select the best answer from list of(score,answer,chunk) candidates produced 
    by running the QA model over all chunks.
    """

    if not candidates:
        return "unknown", ""
    
    candidates = [(s, a, c) for s, a, c in candidates if a.strip()]
    if not candidates:
        return "unknown", ""

    # highest score first, shorter answer breaks ties
    candidates.sort(key=lambda x: (-x[0], len(x[1])))
    
    return candidates[0][1].strip(), candidates[0][2]


# Main QA function 
def answer_question(qa_pipeline, question, document):
    """
    Run the full QA pipeline for a single question-document pair.
    """
    
    chunks     = chunk_document(document)
    candidates = []

    #run model on every chunk and collect candidates
    for chunk in chunks:
        try:
            result = qa_pipeline(
                question=question,
                context=chunk,
                max_answer_len=MAX_LEN, 
                handle_impossible_answer=False 
            )
            if result["answer"].strip():
                #store score, answer and source chunk
                candidates.append((
                    result["score"],
                    result["answer"].strip(),
                    chunk
                ))
        except Exception:
            continue

    # Safety fallback , run on the the first 1500 chars if nothing matched
    if not candidates:
        try:
            fallback = qa_pipeline(
                question=question,
                context=document[:1500],
                max_answer_len=MAX_LEN,
                handle_impossible_answer=False
            )
            return fallback["answer"].strip() or "unknown"
        except Exception:
            return "unknown"

    best_answer, best_chunk = select_best_answer(candidates)

    best_answer = extend_span_forward(best_answer, best_chunk)

    best_answer = strip_leading_article(best_answer)
    
    return best_answer


# PIPELINE RUNNER
def run_pipeline(input_path=INPUT_FILE, output_path=OUTPUT_FILE):
    """
    end to end pipeline
    """
    
    print(f"Loading input from '{input_path}' ")
    samples = load_input(input_path)
    print(f"  {len(samples)} sample(s) found.")

    #load the QA model once, (expensive operation)
    print(f"\nLoading QA model: {MODEL_NAME}")
    qa = pipeline(
        "question-answering",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME
    )
    print("Model is ready\n")

    predictions = []
    
    #process each sample
    for i, sample in enumerate(samples, 1):
        qid      = sample["question_id"]
        question = sample["question"]
        document = sample["document"]

        print(f"[{i}/{len(samples)}] {qid}: {question[:70]},,,,")
        answer = answer_question(qa, question, document)
        print(f"--->> {answer}\n")

        #build prediction entry in the required output format
        predictions.append({"question_id": qid, "answer": answer})

    #write all prediction to output JSON File
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    
    print(f"Done {len(predictions)} prediction(s) written to '{output_path}'.")

if __name__ == "__main__":
    run_pipeline()