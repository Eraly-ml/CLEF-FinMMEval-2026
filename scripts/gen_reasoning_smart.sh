#!/bin/bash
# scripts/gen_reasoning_smart.sh
#
# Smart Reasoning Generation with Data Balancing
# - Small datasets (Arabic/Spanish): Process ALL rows
# - Large datasets (BhashaBench): Sample 1000 rows for balance
#
# Prerequisites:
#   huggingface-cli login
#   gemini CLI installed and configured

set -e

SAMPLE_SIZE=1000
DATA_RAW="data/raw"
DATA_PROCESSED="data/processed"

mkdir -p "$DATA_PROCESSED"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}=================================================="
echo "   CLEF FinMMEval - Smart Reasoning Generator"
echo -e "==================================================${NC}"
echo ""

# Prompt for Gemini
REASONING_PROMPT='You are a CFA-certified financial expert. Your task is to generate Chain-of-Thought reasoning for financial questions.

Input: A JSON object with a financial question from an MCQ exam.

Instructions:
1. If the text is in Arabic/Hindi/Spanish, internally translate the core concepts to English.
2. Analyze the question and available choices step-by-step.
3. Generate clear, educational reasoning explaining WHY the correct answer is correct.
4. Keep reasoning concise (3-5 sentences max).

Output: Return ONLY valid JSON with these fields:
{
  "id": "<original id>",
  "query": "<original query>",
  "answer": "<original answer>",
  "reasoning": "<your step-by-step reasoning in English>",
  "language": "<detected language: arabic/hindi/spanish/english/other>"
}'

process_file() {
    local file=$1
    local is_large=$2
    local basename=$(basename "$file" .jsonl)
    local dirname=$(dirname "$file" | sed "s|$DATA_RAW|$DATA_PROCESSED|")
    local output_path="$dirname/${basename}_cot.jsonl"
    
    mkdir -p "$dirname"
    
    local line_count=$(wc -l < "$file")
    
    echo -e "${BLUE}==================================================${NC}"
    echo -e "Processing: ${GREEN}$(basename "$file")${NC}"
    echo "  Lines: $line_count"
    
    # Determine input
    local input_file="$file"
    
    if [ "$is_large" = "true" ] && [ "$line_count" -gt "$SAMPLE_SIZE" ]; then
        echo -e "  ${YELLOW}⚠️  Large file! Sampling $SAMPLE_SIZE rows for balanced training${NC}"
        local temp_file=$(mktemp)
        shuf "$file" | head -n "$SAMPLE_SIZE" > "$temp_file"
        input_file="$temp_file"
        line_count=$SAMPLE_SIZE
    fi
    
    echo "  Processing $line_count rows..."
    echo "  Output: $output_path"
    
    # Process with Gemini (line by line for better error handling)
    local processed=0
    local failed=0
    
    while IFS= read -r line; do
        if [ -n "$line" ]; then
            result=$(echo "$line" | gemini -p "$REASONING_PROMPT" 2>/dev/null || echo "")
            if [ -n "$result" ]; then
                echo "$result" >> "$output_path"
                ((processed++))
            else
                ((failed++))
            fi
            
            # Progress indicator every 50 lines
            if [ $((processed % 50)) -eq 0 ]; then
                echo -e "    Progress: $processed/$line_count processed, $failed failed"
            fi
        fi
    done < "$input_file"
    
    # Cleanup temp file if created
    if [ "$is_large" = "true" ] && [ -f "$temp_file" ]; then
        rm -f "$temp_file"
    fi
    
    echo -e "  ${GREEN}✅ Done: $processed processed, $failed failed${NC}"
}

# Stats tracking
start_time=$(date +%s)

echo "Phase 1: Processing SMALL datasets (full)..."
echo "  - Arabic, Spanish, Multilingual"
echo ""

# Process small datasets (not BhashaBench)
find "$DATA_RAW" -name "*.jsonl" | grep -v -i "bhashabench" | sort | while read f; do
    if [ -f "$f" ]; then
        process_file "$f" "false"
    fi
done

echo ""
echo "Phase 2: Processing LARGE datasets (sampled)..."
echo "  - BhashaBench (Hindi/English) - sampling $SAMPLE_SIZE rows"
echo ""

# Process large datasets with sampling
find "$DATA_RAW" -name "*.jsonl" | grep -i "bhashabench" | sort | while read f; do
    if [ -f "$f" ]; then
        process_file "$f" "true"
    fi
done

end_time=$(date +%s)
duration=$((end_time - start_time))

echo ""
echo -e "${GREEN}=================================================="
echo "   GENERATION COMPLETE"
echo "==================================================${NC}"
echo "Duration: $((duration / 60)) min $((duration % 60)) sec"
echo ""
echo "Output files:"
find "$DATA_PROCESSED" -name "*_cot.jsonl" -exec ls -lh {} \;
echo ""
echo "Next step: python src/train.py data.train_path=data/processed/..."
