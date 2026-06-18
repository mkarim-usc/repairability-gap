from datasets import load_dataset

def download_and_split_simpleqa():
    print("Connecting to Hugging Face...")
    
    try:
        # Load the verified dataset using the correct 'eval' split
        # This contains exactly 1,000 rows
        full_dataset = load_dataset("google/simpleqa-verified", split="eval")
        
        # Shuffle to ensure variety in both sets
        full_dataset = full_dataset.shuffle(seed=42)
        
        # Split 1,000 samples into two 500-sample sets
        # (This is the only way to ensure 'Train' doesn't see 'Verify' questions)
        train_data = full_dataset.select(range(0, 500))
        verify_data = full_dataset.select(range(500, 1000))
        full_dataset.to_json("simpleqa_full_1000_new.jsonl")
        # Save to JSONL
        train_data.to_json("simpleqa_train_500.jsonl")
        verify_data.to_json("simpleqa_verify_500.jsonl")

        print("-" * 30)
        print("Success!")
        print(f"Total verified samples found: {len(full_dataset)}")
        print(f"Saved 500 samples to simpleqa_train_500.jsonl")
        print(f"Saved 500 samples to simpleqa_verify_500.jsonl")
        print("-" * 30)
        print("Note: Since the verified repo only has 1,000 samples total,")
        print("we split them 50/50 to prevent data overlap.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    download_and_split_simpleqa()
