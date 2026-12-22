import time 
import numpy as np 
import torch 
import gradio as gr 
import spaces 
from PIL import Image 
from transformers import AutoConfig, AutoModelForCausalLM 
from janus.models  import MultiModalityCausalLM, VLChatProcessor 
from janus.utils.io  import load_pil_images 
from Upsample import RealESRGAN
from image_sampling import image_generator, sample_image_token
 
# 全局配置 
MODEL_PATH = "deepseek-ai/Janus-Pro-1B"
DEVICE = torch.device("cuda"  if torch.cuda.is_available()  else "cpu")
DTYPE = torch.bfloat16  if torch.cuda.is_available()  else torch.float16  
 
# 初始化模型和处理器 
config = AutoConfig.from_pretrained(MODEL_PATH) 
config.language_config._attn_implementation  = 'eager'
 
vl_gpt = AutoModelForCausalLM.from_pretrained( 
    MODEL_PATH,
    language_config=config.language_config, 
    trust_remote_code=True 
).to(DEVICE, dtype=DTYPE)
 
vl_chat_processor = VLChatProcessor.from_pretrained(MODEL_PATH) 
tokenizer = vl_chat_processor.tokenizer  
 
# 超分辨率模型初始化 
sr_model = RealESRGAN(DEVICE, scale=2)
sr_model.load_weights('weights/RealESRGAN_x2.pth',  download=False)
 
def set_seed(seed):
    """设置全局随机种子"""
    torch.manual_seed(seed) 
    np.random.seed(seed) 
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed(seed) 
 
@torch.inference_mode() 
@spaces.GPU(duration=120)
def multimodal_understanding(image, question, seed=42, top_p=0.95, temperature=0.1):
    """多模态问答处理"""
    torch.cuda.empty_cache() 
    set_seed(seed)
    
    # 准备对话格式 
    conversation = [
        {
            "role": "<|User|>",
            "content": f"<image_placeholder>\n{question}",
            "images": [image],
        },
        {"role": "<|Assistant|>", "content": ""},
    ]
    
    # 处理输入 
    pil_images = [Image.fromarray(image)]
    inputs = vl_chat_processor(
        conversations=conversation,
        images=pil_images,
        force_batchify=True 
    ).to(DEVICE, dtype=DTYPE)
    
    # 生成回答 
    inputs_embeds = vl_gpt.prepare_inputs_embeds(**inputs) 
    outputs = vl_gpt.language_model.generate( 
        inputs_embeds=inputs_embeds,
        attention_mask=inputs.attention_mask, 
        pad_token_id=tokenizer.eos_token_id, 
        bos_token_id=tokenizer.bos_token_id, 
        eos_token_id=tokenizer.eos_token_id, 
        max_new_tokens=512,
        do_sample=temperature > 0,
        temperature=temperature,
        top_p=top_p,
        use_cache=True 
    )
    
    return tokenizer.decode(outputs[0].cpu().tolist(),  skip_special_tokens=True)
 
@torch.inference_mode() 
def generate(input_ids, width=384, height=384, temperature=1.0, parallel_size=1, cfg_weight=5, 
             image_token_num_per_image=576, patch_size=16, generator=None):
    """严格保持原始函数名和调用关系"""
    # 原始代码中的generate函数保持不变 
    tokens = torch.zeros((parallel_size  * 2, len(input_ids)), dtype=torch.int,  device=DEVICE)
    for i in range(parallel_size * 2):
        tokens[i, :] = input_ids 
        if i % 2 != 0:
            tokens[i, 1:-1] = vl_chat_processor.pad_id  
    
    inputs_embeds = vl_gpt.language_model.get_input_embeddings()(tokens) 
    generated_tokens = torch.zeros((parallel_size,  image_token_num_per_image), dtype=torch.int,  device=DEVICE)
 
    pkv = None 
    for i in range(image_token_num_per_image):
        outputs = vl_gpt.language_model.model( 
            inputs_embeds=inputs_embeds,
            use_cache=True,
            past_key_values=pkv 
        )
        pkv = outputs.past_key_values  
        
        logits = vl_gpt.gen_head(outputs.last_hidden_state[:,  -1, :])
        logit_cond = logits[0::2, :]
        logit_uncond = logits[1::2, :]
        logits = logit_uncond + cfg_weight * (logit_cond - logit_uncond)
        
        next_token = sample_image_token(logits, temperature, generator)
        generated_tokens[:, i] = next_token.squeeze(dim=-1) 
        
        # 保持原始拼接方式 
        next_token = torch.cat([next_token.unsqueeze(dim=1),  next_token.unsqueeze(dim=1)],  dim=1).view(-1)
        
        img_embeds = vl_gpt.prepare_gen_img_embeds(next_token) 
        inputs_embeds = img_embeds.unsqueeze(1) 
 
    patches = vl_gpt.gen_vision_model.decode_code( 
        generated_tokens.to(dtype=torch.int), 
        shape=[parallel_size, 8, width//patch_size, height//patch_size]
    )
    return generated_tokens, patches 
 
def unpack(dec, width, height, parallel_size=1):
    """图像解码函数（必须与原始代码完全一致）"""
    dec = dec.to(torch.float32).cpu().numpy().transpose(0,  2, 3, 1)
    dec = np.clip((dec  + 1) / 2 * 255, 0, 255).astype(np.uint8) 
    visual_img = np.zeros((parallel_size,  width, height, 3), dtype=np.uint8) 
    visual_img[:, :, :] = dec 
    return [Image.fromarray(visual_img[i]) for i in range(parallel_size)]
 
@torch.inference_mode() 
@spaces.GPU(duration=120)
def generate_image(prompt, seed=1234, guidance=5, t2i_temperature=1.0, num_images=1):
    """保持原始调用关系"""
    # 保持原始prompt处理逻辑 
    messages = [{'role': '<|User|>', 'content': prompt},
                {'role': '<|Assistant|>', 'content': ''}]
    text = vl_chat_processor.apply_sft_template_for_multi_turn_prompts( 
        conversations=messages,
        sft_format=vl_chat_processor.sft_format, 
        system_prompt=''
    ) + vl_chat_processor.image_start_tag  
    
    input_ids = torch.LongTensor(tokenizer.encode(text)).to(DEVICE) 
    
    # 调用原始generate函数（非generate_tokens）
    output, patches = generate(
        input_ids,
        width=384,
        height=384,
        cfg_weight=guidance,
        temperature=t2i_temperature,
        generator=image_generator(input_ids.device, seed),
        parallel_size=num_images 
    )
    
    # 调用unpack函数，使用用户指定的parallel_size 
    images = unpack(patches, 384, 384, parallel_size=num_images)
    
    return [image_upsample(img) for img in images]
 
@spaces.GPU(duration=60)
def image_upsample(img):
    """图像超分辨率处理"""
    if img is None:
        raise ValueError("Invalid image input")
    if max(img.size)  >= 5000:
        raise ValueError("Image size exceeds maximum limit (5000px)")
    
    return sr_model.predict(img.convert("RGB")) 
 
# Gradio界面 
with gr.Blocks(title="DeepSeek多模态大模型Janus Pro") as demo:
 
    # 文本到图像生成模块 
    with gr.Tab("★文生图大模型★"):
        gr.Markdown("## 基于文字生成图像(1B模型)")
        with gr.Row():
            with gr.Column():
                prompt_input = gr.Textbox(label="提示词", placeholder="在此输入提示词（需要用英文）...")
                seed_input = gr.Number(1234, label="随机种子(默认即可)", precision=0)
                num_images = gr.Slider(1, 10, 5, step=1, label="生成图片数量")
                cfg_weight = gr.Slider(1.0, 10.0, 8.0, step=0.5, label="引导强度(数值越高越精准，但缺乏创意)")
                t2i_temp = gr.Slider(0.0, 1.0, 0.5, label="开放性(数值越高越抽象)")
            image_output = gr.Gallery(label="待生成图片", columns=2, height=600)
        generate_button = gr.Button("点我生成")
 
    # 多模态问答模块 
    with gr.Tab("多模态问答处理"):
        gr.Markdown("## 基于图像的Q&A(1B模型)")
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="上传图像")
                question_input = gr.Textbox(label="您的问题：", placeholder="在此输入关于您上传图像的问题...")
                und_seed = gr.Number(42, label="随机种子(默认即可)", precision=0)
                top_p = gr.Slider(0.0, 1.0, 0.95, label="Top-p采样(默认即可)")
                temperature = gr.Slider(0.0, 1.0, 0.1, label="开放性(数值越高回答越抽象)")
            understanding_output = gr.Textbox(label="回答", interactive=False)
        understanding_button = gr.Button("点击生成回答")
 
    # 事件绑定 
    understanding_button.click( 
        multimodal_understanding,
        inputs=[image_input, question_input, und_seed, top_p, temperature],
        outputs=understanding_output 
    )
    generate_button.click( 
        generate_image,
        inputs=[prompt_input, seed_input, cfg_weight, t2i_temp, num_images],
        outputs=image_output 
    )
 
if __name__ == "__main__":
    demo.launch(inbrowser=True) 