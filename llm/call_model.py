from huggingface_hub import hf_hub_download
from llama_cpp import Llama

print("--- Đang kiểm tra và tải mô hình từ Hugging Face... ---")
model_path = hf_hub_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    filename="qwen2.5-1.5b-instruct-q4_k_m.gguf" # 4-bit version
)

llm = Llama(
    model_path=model_path,
    n_ctx=2048,  # context limit
    n_threads=4, # CPU cores
)

context = "Chính sách bảo hành của công ty đối với sản phẩm điện tử là 24 tháng kể từ ngày mua."
question = "Sản phẩm điện tử được bảo hành bao lâu?"

prompt = f"<|im_start|>system\nBạn là trợ lý ảo. Hãy trả lời câu hỏi dựa vào ngữ cảnh sau: {context}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

output = llm(
    prompt,
    max_tokens=512,
    temperature=0.3,
    stop=["<|im_end|>"] 
)

print(output["choices"][0]["text"])