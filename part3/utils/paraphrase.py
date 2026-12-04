import time
import argparse
import pickle
import json
import os
import random

import nltk
from nltk.tokenize import sent_tokenize
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

# Prefer project NLTK data (home quota is full; ~/nltk_data/punkt_tab may be incomplete)
_NLTK_DATA = os.environ.get("NLTK_DATA", "/projects/0/gusr0466/eilia/nltk_data")
if _NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DATA)


#This coding block for the DipperParaphraser class is borrowed by the authors of the original paper as the suggested
#method to use their model. See https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl for more details.
class DipperParaphraser(object):
    def __init__(self, model="kalpeshk2011/dipper-paraphraser-xxl", verbose=True):
        time1 = time.time()
        self.tokenizer = T5Tokenizer.from_pretrained('google/t5-v1_1-xxl')
        self.model = T5ForConditionalGeneration.from_pretrained(model, device_map="auto", torch_dtype=torch.float16)
        if verbose:
            print(f"{model} model loaded in {time.time() - time1}")
        self.model.cuda()
        self.model.eval()

    def paraphrase(self, input_text, lex_diversity, order_diversity, prefix="", sent_interval=3, **kwargs):
        """Paraphrase a text using the DIPPER model.

        Args:
            input_text (str): The text to paraphrase. Make sure to mark the sentence to be paraphrased between <sent> and </sent> blocks, keeping space on either side.
            lex_diversity (int): The lexical diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
            order_diversity (int): The order diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
            **kwargs: Additional keyword arguments like top_p, top_k, max_length.
        """
        assert lex_diversity in [0, 20, 40, 60, 80, 100], "Lexical diversity must be one of 0, 20, 40, 60, 80, 100."
        assert order_diversity in [0, 20, 40, 60, 80, 100], "Order diversity must be one of 0, 20, 40, 60, 80, 100."

        lex_code = int(100 - lex_diversity)
        order_code = int(100 - order_diversity)

        input_text = " ".join(input_text.split())
        sentences = sent_tokenize(input_text)
        prefix = " ".join(prefix.replace("\n", " ").split())
        output_text = ""

        for sent_idx in range(0, len(sentences), sent_interval):
            curr_sent_window = " ".join(sentences[sent_idx:sent_idx + sent_interval])
            final_input_text = f"lexical = {lex_code}, order = {order_code}"
            if prefix:
                final_input_text += f" {prefix}"
            final_input_text += f" <sent> {curr_sent_window} </sent>"

            final_input = self.tokenizer([final_input_text], return_tensors="pt")
            final_input = {k: v.cuda() for k, v in final_input.items()}

            with torch.inference_mode():
                outputs = self.model.generate(**final_input, **kwargs)
            outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            prefix += " " + outputs[0]
            output_text += " " + outputs[0]

        return output_text

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--paraphrase_model", type=str, default="DipperParaphraser")
    args.add_argument("--fold", type=int, default=0)
    args.add_argument("--input_path", type=str, default="/home/eilia/nlp1/part3/data/cross_validation_sets.pkl")
    args.add_argument("--output_path", type=str, default="/home/eilia/nlp1/part3/data/paraphrases")
    # One or more lexical diversity levels; the paraphraser is loaded once and reused for all of them.
    args.add_argument("--lex_diversity", type=int, nargs="+", default=[40])
    args.add_argument("--order_diversity", type=int, default=20)
    args.add_argument("--top_p", type=float, default=0.75)
    args.add_argument("--top_k", type=int, default=None)
    args.add_argument("--max_length", type=int, default=512)
    args.add_argument("--do_sample", type=bool, default=True)
    args.add_argument("--num_samples_per_class", type=int, default=100)
    # Skip very short SST-2 fragments (e.g. "to call this film a lump of coal"), which paraphrase poorly.
    args.add_argument("--min_words", type=int, default=0)
    # If set, outputs go to <output_path>/<model>/lex{L}_order{O}/<fold>/ so levels don't overwrite each other.
    # Without it, the original layout <output_path>/<model>/<fold>/ is kept (single level only).
    args.add_argument("--per_level_dirs", action="store_true")
    args.add_argument("--seed", type=int, default=42)
    args = args.parse_args()

    if not args.per_level_dirs and len(args.lex_diversity) > 1:
        raise ValueError("Use --per_level_dirs when passing more than one --lex_diversity value")

    # Load cross validation sets
    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)
    set_validation = sets[0][args.fold]["validation"]

    # Sample the originals once, so every diversity level paraphrases the same sentences.
    random.seed(args.seed)
    sampled = []
    for label in sorted(set(label for _, label in set_validation)):
        idx_class = [idx for idx, (sentence, l) in enumerate(set_validation)
                     if l == label and len(sentence.split()) >= args.min_words]
        sampled.extend(random.sample(idx_class, args.num_samples_per_class))

    base_dir = os.path.join(args.output_path, args.paraphrase_model)

    # The unparaphrased originals, in the same layout, as the reference condition for accuracy/consistency.
    if args.per_level_dirs:
        orig_dir = os.path.join(base_dir, "original", str(args.fold))
        os.makedirs(orig_dir, exist_ok=True)
        with open(f"{orig_dir}/paraphrases_for_generation.pkl", "wb") as f:
            pickle.dump([set_validation[idx] for idx in sampled], f)
        with open(f"{orig_dir}/paraphrases.json", "w") as f:
            json.dump([{"sentence": set_validation[idx][0], "paraphrased_sentence": set_validation[idx][0],
                        "label": set_validation[idx][1], "original_order_idx": idx} for idx in sampled], f)

    if args.paraphrase_model == "DipperParaphraser":
        dp = DipperParaphraser()
    else:
        raise ValueError(f"Paraphrase model {args.paraphrase_model} not supported")

    for lex in args.lex_diversity:
        if args.per_level_dirs:
            output_path = os.path.join(base_dir, f"lex{lex}_order{args.order_diversity}", str(args.fold))
        else:
            output_path = os.path.join(base_dir, str(args.fold))
        os.makedirs(output_path, exist_ok=True)

        paraphrases = []
        gen_text = []
        for idx in sampled:
            sentence, label = set_validation[idx]
            paraphrased_text = dp.paraphrase(sentence, lex_diversity=lex, order_diversity=args.order_diversity, do_sample=args.do_sample, top_p=args.top_p, top_k=args.top_k, max_length=args.max_length)
            paraphrases.append({"sentence": sentence, "paraphrased_sentence": paraphrased_text, "label": label, "original_order_idx": idx})
            gen_text.append((paraphrased_text, label))

            if len(paraphrases) % 100 == 0:
                print(f"lex={lex}: {len(paraphrases)}/{len(sampled)}", flush=True)
                with open(f"{output_path}/paraphrases.json", "w") as f:
                    json.dump(paraphrases, f)
                with open(f"{output_path}/paraphrases_for_generation.pkl", "wb") as f:
                    pickle.dump(gen_text, f)

        with open(f"{output_path}/paraphrases.json", "w") as f:
            json.dump(paraphrases, f)
        with open(f"{output_path}/paraphrases_for_generation.pkl", "wb") as f:
            pickle.dump(gen_text, f)

        #Save experiments metadata
        metadata = {
            "paraphrase_model": args.paraphrase_model,
            "fold": args.fold,
            "lex_diversity": lex,
            "order_diversity": args.order_diversity,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_length": args.max_length,
            "do_sample": args.do_sample,
            "num_samples_per_class": args.num_samples_per_class,
            "min_words": args.min_words,
            "seed": args.seed,
        }
        with open(f"{output_path}/metadata.json", "w") as f:
            json.dump(metadata, f)
