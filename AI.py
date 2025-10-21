import tkinter as tk
from tkinter import scrolledtext, filedialog, messagebox, ttk
from PIL import Image, ImageTk, PngImagePlugin
import threading
import torch
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSeq2SeqLM
from diffusers import StableDiffusionPipeline

# 解决libpng警告（避免图像加载报错）
PngImagePlugin.MAX_TEXT_CHUNK = 0

# 确保中文显示正常（适配界面文字）
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

class OfflineAIGenerator:
    def __init__(self, root):
        self.root = root
        self.root.title("生成式AI")
        self.root.geometry("1000x700")
        self.root.minsize(800, 600)

        # 模型状态标记（控制按钮可用性）
        self.text_model_loaded = False
        self.image_model_loaded = False

        # 创建标签页（文生文/文生图/模型设置）
        self.tab_control = ttk.Notebook(root)
        self.text_tab = ttk.Frame(self.tab_control)
        self.tab_control.add(self.text_tab, text="文生文")
        self.image_tab = ttk.Frame(self.tab_control)
        self.tab_control.add(self.image_tab, text="文生图")
        self.model_tab = ttk.Frame(self.tab_control)
        self.tab_control.add(self.model_tab, text="模型设置")
        self.tab_control.pack(expand=1, fill="both")

        # 初始化各标签页界面
        self.init_text_tab()
        self.init_image_tab()
        self.init_model_tab()

        # 核心变量初始化
        self.chat_history = []  # 对话历史
        self.current_image = None  # 存储生成的图像
        self.device = "cuda" if torch.cuda.is_available() else "cpu"  # 自动检测设备（GPU/CPU）
        self.text_model = None  # 文本模型实例
        self.text_tokenizer = None  # 文本模型分词器
        self.text_model_type = ""  # 标记模型类型（causal/seq2seq，适配生成逻辑）
        self.image_pipeline = None  # 图像生成流水线

        # 模型缓存路径（统一存储，避免重复下载）
        self.cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

        # 初始状态提示
        self.update_status(f"当前设备: {self.device} | 模型缓存路径: {self.cache_dir}")

    def init_text_tab(self):
        """初始化文生文标签页界面"""
        # 状态提示标签
        self.text_status = ttk.Label(self.text_tab, text="等待加载文本模型...", foreground="#666")
        self.text_status.pack(padx=10, pady=5, anchor=tk.W)

        # 对话显示区域（只读）
        self.chat_display = scrolledtext.ScrolledText(
            self.text_tab, wrap=tk.WORD, state=tk.DISABLED, font=("微软雅黑", 10)
        )
        self.chat_display.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)
        # 配置对话文字颜色（用户蓝/AI绿/错误红）
        self.chat_display.tag_config("user", foreground="#1E90FF", font=("微软雅黑", 10, "bold"))
        self.chat_display.tag_config("ai", foreground="#228B22", font=("微软雅黑", 10, "bold"))
        self.chat_display.tag_config("error", foreground="#DC143C", font=("微软雅黑", 10))

        # 输入与按钮区域
        input_frame = ttk.Frame(self.text_tab)
        input_frame.pack(padx=10, pady=5, fill=tk.X)

        # 文本输入框（支持多行）
        self.text_input = scrolledtext.ScrolledText(
            input_frame, wrap=tk.WORD, height=3, font=("微软雅黑", 10)
        )
        self.text_input.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        # 绑定Enter键发送（Shift+Enter换行）
        self.text_input.bind("<Return>", lambda e: self.send_text() if not e.state & 0x10 else None)

        # 功能按钮区域
        button_frame = ttk.Frame(input_frame)
        button_frame.pack(side=tk.RIGHT)

        self.send_btn = ttk.Button(button_frame, text="发送", command=self.send_text, state=tk.DISABLED)
        self.send_btn.pack(pady=5, padx=2, fill=tk.X)

        self.clear_btn = ttk.Button(button_frame, text="清空对话", command=self.clear_chat)
        self.clear_btn.pack(pady=5, padx=2, fill=tk.X)

    def init_image_tab(self):
        """初始化文生图标签页界面（关键修改：固定图像尺寸为512×512）"""
        self.image_status = ttk.Label(self.image_tab, text="等待加载图像模型... | 固定尺寸：512×512", foreground="#666")
        self.image_status.pack(padx=10, pady=5, anchor=tk.W)

        # 图像描述输入区域
        prompt_frame = ttk.Frame(self.image_tab)
        prompt_frame.pack(padx=10, pady=10, fill=tk.X)
        ttk.Label(prompt_frame, text="图像描述:").pack(anchor=tk.W)
        self.image_prompt = scrolledtext.ScrolledText(
            prompt_frame, wrap=tk.WORD, height=3, font=("微软雅黑", 10)
        )
        self.image_prompt.pack(fill=tk.X, expand=True)

        # 图像参数配置区域
        params_frame = ttk.Frame(self.image_tab)
        params_frame.pack(padx=10, fill=tk.X)

        # 替换尺寸选择框为固定文本，用户无法修改
        ttk.Label(params_frame, text="图像尺寸:").pack(side=tk.LEFT, padx=5)
        self.image_size = tk.StringVar(value="512x512")
        # 用Label显示固定尺寸，而非可编辑的Combobox
        size_label = ttk.Label(params_frame, textvariable=self.image_size)
        size_label.pack(side=tk.LEFT, padx=5)

        ttk.Label(params_frame, text="生成步骤:").pack(side=tk.LEFT, padx=5)
        self.image_steps = tk.StringVar(value="20")
        steps_options = ttk.Combobox(
            params_frame, textvariable=self.image_steps, values=["10", "20", "30"], width=5
        )
        steps_options.pack(side=tk.LEFT, padx=5)

        self.generate_img_btn = ttk.Button(
            params_frame, text="生成图像", command=self.generate_image, state=tk.DISABLED
        )
        self.generate_img_btn.pack(side=tk.RIGHT, padx=10)

        # 图像显示区域
        self.image_frame = ttk.Frame(self.image_tab, borderwidth=1, relief=tk.SUNKEN)
        self.image_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        self.image_display = ttk.Label(
            self.image_frame, text="生成的图像将显示在这里", font=("微软雅黑", 12)
        )
        self.image_display.pack(fill=tk.BOTH, expand=True)

        # 图像保存按钮
        img_btn_frame = ttk.Frame(self.image_tab)
        img_btn_frame.pack(padx=10, pady=5, fill=tk.X)
        self.save_img_btn = ttk.Button(
            img_btn_frame, text="保存图像", command=self.save_image, state=tk.DISABLED
        )
        self.save_img_btn.pack(side=tk.RIGHT, padx=5)

    def init_model_tab(self):
        """初始化模型设置标签页（核心：加入distilgpt2和gpt2-medium）"""
        frame = ttk.Frame(self.model_tab, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)

        # 标题
        ttk.Label(frame, text="模型加载设置", font=("微软雅黑", 12, "bold")).pack(anchor=tk.W, pady=10)

        # 文本模型选择区域（重点：加入目标模型）
        text_model_frame = ttk.LabelFrame(frame, text="文本生成模型（文生文）")
        text_model_frame.pack(fill=tk.X, pady=10, padx=5)

        self.text_model_choice = tk.StringVar(value="distilgpt2")
        ttk.Radiobutton(
            text_model_frame,
            text="distilgpt2(350MB)",
            variable=self.text_model_choice,
            value="distilgpt2"
        ).pack(anchor=tk.W, padx=10, pady=5)

        # 文本模型加载按钮
        self.load_text_btn = ttk.Button(
            text_model_frame, text="加载文本模型", command=self.load_text_model
        )
        self.load_text_btn.pack(pady=10, padx=10, fill=tk.X)

        # 图像模型区域（保留原有逻辑）
        image_model_frame = ttk.LabelFrame(frame, text="图像生成模型")
        image_model_frame.pack(fill=tk.X, pady=10, padx=5)

        self.image_model_choice = tk.StringVar(value="hf-internal-testing/tiny-stable-diffusion-torch")
        ttk.Radiobutton(
            image_model_frame,
            text="Stable Diffusion v1.4（4GB+，GPU推荐）",
            variable=self.image_model_choice,
            value="CompVis/stable-diffusion-v1-4"
        ).pack(anchor=tk.W, padx=10, pady=5)

        self.load_image_btn = ttk.Button(
            image_model_frame, text="加载图像模型", command=self.load_image_model
        )
        self.load_image_btn.pack(pady=10, padx=10, fill=tk.X)

        # 全局状态提示
        self.status_label = ttk.Label(
            frame, text="请选择文本模型并点击「加载文本模型」开始使用", foreground="#0066CC", font=("微软雅黑", 10)
        )
        self.status_label.pack(anchor=tk.W, pady=20)

    def update_status(self, message, is_error=False):
        """更新全局状态提示（错误红色/正常蓝色）"""
        color = "red" if is_error else "#0066CC"
        self.status_label.config(text=message, foreground=color)
        print(f"【状态】{message}")  # 同时打印到控制台

    def load_text_model(self):
        selected_model = self.text_model_choice.get()
        self.update_status(f"正在加载文本模型：{selected_model}...（首次加载需下载）")
        self.load_text_btn.config(state=tk.DISABLED)  # 禁用按钮防止重复点击
        threading.Thread(target=self._load_text_model_thread, daemon=True).start()

    def _load_text_model_thread(self):
        try:
            selected_model = self.text_model_choice.get()
            dtype = torch.float16 if self.device == "cuda" else torch.float32  # 设备适配精度

            if selected_model in ["distilgpt2", "gpt2-medium"]:
                # 加载因果语言模型
                self.text_tokenizer = AutoTokenizer.from_pretrained(
                    selected_model, cache_dir=self.cache_dir, padding_side="right"  # 右填充避免生成报错
                )
                # 为GPT类模型设置pad_token（默认无pad_token，需手动指定为eos_token）
                if self.text_tokenizer.pad_token is None:
                    self.text_tokenizer.pad_token = self.text_tokenizer.eos_token

                self.text_model = AutoModelForCausalLM.from_pretrained(
                    selected_model, cache_dir=self.cache_dir, torch_dtype=dtype
                ).to(self.device)
                self.text_model_type = "causal"  # 标记为因果语言模型

            else:
                self.text_tokenizer = AutoTokenizer.from_pretrained(
                    selected_model, cache_dir=self.cache_dir
                )
                self.text_model = AutoModelForSeq2SeqLM.from_pretrained(
                    selected_model, cache_dir=self.cache_dir, torch_dtype=dtype
                ).to(self.device)
                self.text_model_type = "seq2seq"  # 标记为Seq2Seq模型

            # 模型加载成功后的状态更新
            self.text_model_loaded = True
            self.root.after(0, lambda: self.send_btn.config(state=tk.NORMAL))  # 启用发送按钮
            self.root.after(0, lambda: self.text_status.config(
                text=f"文本模型已加载：{selected_model}", foreground="#228B22"
            ))
            self.root.after(0, lambda: self.update_status(f"文本模型 {selected_model} 加载成功"))

        except Exception as e:
            # 加载失败处理
            error_msg = f"文本模型加载失败：{str(e)}"
            self.root.after(0, lambda: self.update_status(error_msg, is_error=True))
            self.root.after(0, lambda: self.text_status.config(text=error_msg, foreground="red"))
        finally:
            # 无论成功失败，重新启用加载按钮
            self.root.after(0, lambda: self.load_text_btn.config(state=tk.NORMAL))

    def load_image_model(self):
        selected_model = self.image_model_choice.get()
        self.update_status(f"正在加载图像模型：{selected_model}...")
        self.load_image_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._load_image_model_thread, daemon=True).start()

    def _load_image_model_thread(self):
        try:
            selected_model = self.image_model_choice.get()
            dtype = torch.float16 if self.device == "cuda" else torch.float32

            # 加载图像生成流水线（禁用安全检查器避免不必要的过滤）
            self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                selected_model, cache_dir=self.cache_dir, torch_dtype=dtype, safety_checker=None
            )
            # 设备适配（GPU直接移动，CPU启用内存优化）
            if self.device == "cuda":
                self.image_pipeline = self.image_pipeline.to("cuda")
            else:
                self.image_pipeline.enable_sequential_cpu_offload()  # CPU内存优化

            # 加载成功更新
            self.image_model_loaded = True
            self.root.after(0, lambda: self.generate_img_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.image_status.config(
                text=f"图像模型已加载：{selected_model}", foreground="#228B22"
            ))
            self.root.after(0, lambda: self.update_status(f"图像模型 {selected_model} 加载成功"))

        except Exception as e:
            error_msg = f"图像模型加载失败：{str(e)}"
            self.root.after(0, lambda: self.update_status(error_msg, is_error=True))
            self.root.after(0, lambda: self.image_status.config(text=error_msg, foreground="red"))
        finally:
            self.root.after(0, lambda: self.load_image_btn.config(state=tk.NORMAL))

    def send_text(self):
        user_input = self.text_input.get("1.0", tk.END).strip()
        if not user_input or not self.text_model_loaded:
            return  # 空输入或模型未加载时不执行

        # 清空输入框+显示用户消息
        self.text_input.delete("1.0", tk.END)
        self.update_chat_display(f"你：{user_input}", role="user")
        # 记录对话历史（用于上下文关联）
        self.chat_history.append({"user": user_input, "ai": ""})

        # 禁用发送按钮+显示"思考中"占位
        self.send_btn.config(state=tk.DISABLED)
        self.update_chat_display("AI：正在思考...", role="ai")

        # 启动线程生成回复（避免界面卡死）
        threading.Thread(target=self.generate_text_response, args=(user_input,), daemon=True).start()

    def generate_text_response(self, user_input):
        try:
            # 1. 构建对话上下文
            prompt = self._build_chat_prompt(user_input)

            # 2. 编码输入
            inputs = self.text_tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,  # 超过模型最大长度时截断
                max_length=512,  # 限制最大输入长度
                padding=True  # 自动填充
            ).to(self.device)

            # 3. 按模型类型生成回复
            with torch.no_grad():  # 禁用梯度计算，节省内存
                if self.text_model_type == "causal":
                    outputs = self.text_model.generate(
                        **inputs,
                        max_new_tokens=150,  # 最大生成长度
                        min_new_tokens=20,   # 最小生成长度
                        temperature=0.7,     # 多样性
                        top_p=0.9,           # 采样范围
                        repetition_penalty=1.1,  # 轻微去重
                        do_sample=True,      # 启用采样
                        pad_token_id=self.text_tokenizer.pad_token_id,
                        eos_token_id=self.text_tokenizer.eos_token_id
                    )
                    # 解码：只取模型生成的部分（跳过输入prompt）
                    response = self.text_tokenizer.decode(
                        outputs[0][inputs.input_ids.shape[1]:],  # 从输入长度后开始截取
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=True  # 清理多余空格/换行
                    ).strip()

                else:
                    outputs = self.text_model.generate(
                        **inputs,
                        max_length=inputs.input_ids.shape[1] + 100,
                        temperature=0.7,
                        do_sample=True,
                        top_p=0.9,
                        repetition_penalty=1.2
                    )
                    response = self.text_tokenizer.decode(
                        outputs[0][inputs.input_ids.shape[1]:],
                        skip_special_tokens=True
                    ).strip()

            # 4. 回复优化（兜底+格式调整）
            if not response or len(response) < 10:
                response = "抱歉，我刚才没太理解你的需求～可以再补充一些细节吗？"
            # 复杂问题自动分点（提升可读性）
            elif any(keyword in user_input for keyword in ["怎么", "如何", "步骤", "教程"]):
                response = self._format_response_with_points(response)

            # 5. 更新对话历史和UI
            self.chat_history[-1]["ai"] = response  # 替换"思考中"占位
            self.root.after(0, lambda: self._remove_thinking_placeholder())  # 删除占位文本
            self.root.after(0, lambda: self.update_chat_display(f"AI：{response}", role="ai"))

        except Exception as e:
            error_msg = f"回复生成失败：{str(e)}"
            self.root.after(0, lambda: self._remove_thinking_placeholder())
            self.root.after(0, lambda: self.update_chat_display(error_msg, role="error"))
            self.root.after(0, lambda: self.update_status(error_msg, is_error=True))
        finally:
            self.root.after(0, lambda: self.send_btn.config(state=tk.NORMAL))  # 重新启用发送按钮

    def _build_chat_prompt(self, user_input):
        """构建对话prompt（适配多轮上下文，统一格式）"""
        prompt_parts = ["以下是你与用户的对话，你需要自然地回复用户的问题。"]
        # 保留最近5轮对话（避免输入过长）
        for turn in self.chat_history[-5:]:
            if turn["user"]:  # 只添加非空的用户输入
                prompt_parts.append(f"用户：{turn['user']}")
            if turn["ai"] and turn["ai"] != "正在思考...":  # 跳过"思考中"占位
                prompt_parts.append(f"AI：{turn['ai']}")
        # 添加当前用户输入（最后一句为用户提问，引导模型生成回复）
        prompt_parts.append(f"用户：{user_input}")
        prompt_parts.append("AI：")  # 固定结尾，引导模型生成AI回复
        return "\n".join(prompt_parts)

    def _format_response_with_points(self, response):
        # 按句号/感叹号分割句子（过滤空句）
        sentences = [s.strip() for s in response.replace("。", "|").replace("！", "|").split("|") if s.strip()]
        if len(sentences) <= 2:
            return response  # 少于2句不加分点，避免生硬
        # 生成分点回复
        formatted = "为了让你更清楚，我分点说明：\n"
        for i, sent in enumerate(sentences, 1):
            formatted += f"{i}. {sent}\n"
        return formatted.strip()

    def update_chat_display(self, message, role):
        """更新对话显示区域（按角色应用样式）"""
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.insert(tk.END, message + "\n\n")
        # 按角色添加样式标签
        if role == "user":
            self.chat_display.tag_add("user", "end-3l linestart", "end-2l lineend")
        elif role == "ai":
            self.chat_display.tag_add("ai", "end-3l linestart", "end-2l lineend")
        elif role == "error":
            self.chat_display.tag_add("error", "end-3l linestart", "end-2l lineend")
        self.chat_display.config(state=tk.DISABLED)
        self.chat_display.see(tk.END)  # 自动滚动到底部

    def _remove_thinking_placeholder(self):
        self.chat_display.config(state=tk.NORMAL)
        # 获取最后3行文本（占位文本通常在最后）
        last_lines = self.chat_display.get("end-3l", "end-1l").strip()
        if "AI：正在思考..." in last_lines:
            self.chat_display.delete("end-3l", "end-1l")  # 删除占位行
        self.chat_display.config(state=tk.DISABLED)

    def clear_chat(self):
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete("1.0", tk.END)
        self.chat_display.config(state=tk.DISABLED)
        self.chat_history = []  # 重置对话历史
        self.update_status("对话已清空，可重新开始交流")

    def generate_image(self):
        prompt = self.image_prompt.get("1.0", tk.END).strip()
        if not prompt or not self.image_model_loaded:
            messagebox.showwarning("提示", "请先输入图像描述，并确保图像模型已加载！")
            return

        self.generate_img_btn.config(state=tk.DISABLED)
        self.root.after(0, lambda: self.image_status.config(text="正在生成图像...（耐心等待）"))
        threading.Thread(target=self._generate_image_thread, args=(prompt,), daemon=True).start()

    def _generate_image_thread(self, prompt):
        try:
            # 解析生成参数
            width, height = map(int, self.image_size.get().split("x"))
            steps = int(self.image_steps.get())

            # 生成图像
            image = self.image_pipeline(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=7.5  # 控制图像与prompt的相关性（默认7.5）
            ).images[0]

            # 更新状态和显示
            self.current_image = image
            self.root.after(0, lambda: self._display_image(image))
            self.root.after(0, lambda: self.image_status.config(text="图像生成完成！", foreground="#228B22"))
            self.root.after(0, lambda: self.save_img_btn.config(state=tk.NORMAL))

        except Exception as e:
            error_msg = f"图像生成失败：{str(e)}"
            self.root.after(0, lambda: self.image_status.config(text=error_msg, foreground="red"))
            self.root.after(0, lambda: self.update_status(error_msg, is_error=True))
        finally:
            self.root.after(0, lambda: self.generate_img_btn.config(state=tk.NORMAL))

    def _display_image(self, image):
        max_width = self.image_frame.winfo_width() or 600
        max_height = self.image_frame.winfo_height() or 500
        # 等比例缩放（使用LANCZOS算法保持清晰度）
        image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        self.image_display.config(image=photo, text="")  # 清空占位文本
        self.image_display.image = photo  # 保留引用，避免图像消失

    def save_image(self):
        if not self.current_image:
            return
        # 弹出保存对话框
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG图像", "*.png"), ("JPEG图像", "*.jpg"), ("所有文件", "*.*")],
            initialfile=f"AI生成图像_{self._get_current_time()}.png"
        )
        if not file_path:
            return

        try:
            self.current_image.save(file_path)
            messagebox.showinfo("成功", f"图像已保存至：\n{file_path}")
        except Exception as e:
            messagebox.showerror("错误", f"保存失败：{str(e)}")

    def _get_current_time(self):
        from datetime import datetime
        return datetime.now().strftime("%Y%m%d_%H%M%S")

if __name__ == "__main__":
    import sys
    if sys.platform == "win32":
        import multiprocessing
        multiprocessing.freeze_support()

    root = tk.Tk()
    app = OfflineAIGenerator(root)
    root.mainloop()
