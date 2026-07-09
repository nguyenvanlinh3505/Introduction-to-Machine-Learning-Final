import os, math, gc, re, warnings
import numpy as np
import torch, torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
from transformers import T5EncoderModel, T5Tokenizer, AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
import gymnasium as gym
import gym_pusht
from PIL import Image
from torch.utils.data import Dataset, DataLoader
warnings.filterwarnings("ignore")
import os
os.environ["HTTPS_PROXY"]='http://gtcl-install:2c8OcISWWoXh6pbL@10.8.198.3:3128'
os.environ["CUDA_VISIBLE_DEVICES"]='1'

try:
    from pyvirtualdisplay import Display
    Display(visible=0, size=(400,300)).start()
except Exception as e:
    print(e)

class Config:
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    seed        = 42
    n_seed      = 10           # D_seed: đúng 10 mẫu
    chunk_size  = 16
    img_size    = (224, 224)
    bc_lr       = 3e-4
    n_rounds    = 40          # 100 vòng tiến hoá
    n_envs      = 4           # 10 môi trường ảo song song để thử nghiệm mỗi vòng
    vlm_thresh  = 5            # ngưỡng không quá khắt khe (1-10)
    noise_init  = 1.0
    noise_min   = 0.2
    noise_decay = 0.985
    fm_epochs   = 1            # SmolVLA huấn luyện đúng 1 epoch
    fm_lr       = 1e-4
    vlm_id      = "Qwen/Qwen3-VL-8B-Thinking"
    task_prompt = "The robot must contact the gray T-block and push it until it overlaps as perfectly as possible with the green T-shaped target."

torch.manual_seed(Config.seed); np.random.seed(Config.seed)
print(f"✅ Thiết bị: {Config.device}")


# ---------- D_seed: 10 mẫu từ lerobot/pusht ----------
from lerobot.datasets.lerobot_dataset import LeRobotDataset

print("Đang tải lerobot/pusht...")
lerobot_ds = LeRobotDataset("lerobot/pusht")
sample0    = lerobot_ds[0]
image_key  = next(k for k in sample0.keys() if "image" in k)

hf_df = lerobot_ds.hf_dataset.to_pandas()[["episode_index","index","action","observation.state"]]
episodes  = hf_df["episode_index"].unique()
transform = T.Compose([T.Resize(Config.img_size, antialias=True)])

def load_frame(g_idx):
    f = lerobot_ds[g_idx][image_key]
    if not isinstance(f, torch.Tensor): f = T.ToTensor()(f)
    if f.max() > 1.0: f = f/255.0
    return transform(f)

# Lấy 10 mẫu (mỗi mẫu = 1 đoạn chunk_size action) trải đều trên các episode đầu
D_seed = []
ep_pool = list(episodes[:5])  # dùng vài episode để rút mẫu cho đa dạng
ep_idx = 0
while len(D_seed) < Config.n_seed:
    ep_i = ep_pool[ep_idx % len(ep_pool)]
    ep_df = hf_df[hf_df["episode_index"] == ep_i].reset_index(drop=True)
    g_start = int(ep_df.iloc[0]["index"])
    acts_np = np.array(ep_df["action"].tolist())
    t = np.random.randint(0, max(1, len(ep_df) - Config.chunk_size))
    D_seed.append({
        "image":   load_frame(g_start + t),
        "state":   torch.tensor(np.array(ep_df.iloc[t]["observation.state"])[:2], dtype=torch.float32),
        "text":    Config.task_prompt,
        "actions": torch.tensor(acts_np[t:t+Config.chunk_size], dtype=torch.float32),
    })
    ep_idx += 1

print(f"✅ D_seed: {len(D_seed)} mẫu")

def get_stats(data):
    a = torch.cat([s["actions"] for s in data]); s = torch.stack([s["state"] for s in data])
    return a.mean(0), a.std(0)+1e-6, s.mean(0), s.std(0)+1e-6

class RobotDataset(Dataset):
    def __init__(self, data, am, as_, sm, ss_):
        self.d=data; self.am=am; self.as_=as_; self.sm=sm; self.ss_=ss_
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        s=self.d[i]
        return s["image"], (s["state"]-self.sm)/self.ss_, s["text"], (s["actions"]-self.am)/self.as_

am, as_, sm, ss_ = get_stats(D_seed)
tokenizer = T5Tokenizer.from_pretrained("t5-small", legacy=False)
def tokenize(texts):
    return tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(Config.device)
print("✅ Chuẩn hoá xong.")

# ---------- SuperTiny: ResNet18 (learnable) + T5-small (frozen) + State MLP + 2-layer decoder ----------
class SuperTinyVLM(nn.Module):
    def __init__(self, action_dim=2, chunk_size=16):
        super().__init__()
        self.vis = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.vis.fc = nn.Identity()   # toàn bộ ResNet18 học được (learnable)

        self.txt = T5EncoderModel.from_pretrained("t5-small")
        for p in self.txt.parameters(): p.requires_grad = False   # frozen

        self.state_enc = nn.Sequential(nn.Linear(2,64), nn.ReLU(), nn.Linear(64,256))
        self.vis_proj  = nn.Linear(512,256)
        self.txt_proj  = nn.Linear(512,256)

        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=256, nhead=4, batch_first=True), num_layers=2)
        self.queries = nn.Parameter(torch.randn(1, chunk_size, 256))
        self.head    = nn.Linear(256, action_dim)

    def forward(self, img, state, txt_in):
        B = img.size(0)
        v = self.vis_proj(self.vis(img)).unsqueeze(1)
        with torch.no_grad():
            t = self.txt(**txt_in).last_hidden_state.mean(1)
        t = self.txt_proj(t).unsqueeze(1)
        s = self.state_enc(state).unsqueeze(1)
        mem = torch.cat([v,t,s], dim=1)
        return self.head(self.decoder(self.queries.expand(B,-1,-1), mem))

supertiny = SuperTinyVLM().to(Config.device)
n_train = sum(p.numel() for p in supertiny.parameters() if p.requires_grad)
print(f"✅ SuperTiny sẵn sàng | tham số học được: {n_train:,}")

# ---------- Rollout 1 môi trường ----------
def run_rollout(model, am, as_, sm, ss_, noise_scale=0.0, max_steps=200):
    env = gym.make("gym_pusht/PushT-v0", render_mode="rgb_array")
    obs, _ = env.reset(seed=int(np.random.randint(0,99999)))
    am_g,as_g,sm_g,ss_g = am.to(Config.device),as_.to(Config.device),sm.to(Config.device),ss_.to(Config.device)
    txt_in = tokenize([Config.task_prompt])
    model.eval()
    frames, traj, buffer = [], [], {}
    total_reward = 0.0

    for step in range(max_steps):
        frame = env.render(); frames.append(frame)
        img_t = transform(T.ToTensor()(Image.fromarray(frame))).unsqueeze(0).to(Config.device)
        st = torch.tensor(obs[:2], dtype=torch.float32).unsqueeze(0).to(Config.device)
        st_n = (st - sm_g) / ss_g
        with torch.no_grad():
            pred_n = model(img_t, st_n, txt_in).squeeze(0)
        pred_px = pred_n * as_g + am_g
        if noise_scale > 0:
            pred_px = pred_px + torch.randn_like(pred_px) * noise_scale

        for i in range(Config.chunk_size):
            w = math.exp(-0.15*i)
            buffer.setdefault(step+i, []).append((pred_px[i].cpu().numpy(), w))
        preds = buffer.pop(step, [(pred_px[0].cpu().numpy(), 1.0)])
        action = sum(p[0]*p[1] for p in preds) / sum(p[1] for p in preds)

        traj.append({"image": img_t.squeeze(0).cpu(),
                      "state": torch.tensor(obs[:2], dtype=torch.float32),
                      "action": action.copy()})
        obs, rew, term, trunc, _ = env.step(action)
        total_reward += rew
        if term or trunc:
            frames.append(env.render()); break

    env.close()
    return frames, traj, total_reward


import re
import torch
import numpy as np
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

# ---------- VLM giám khảo: Qwen3-VL-8B-Thinking ----------
print("Đang tải VLM giám khảo Qwen3 ...")

quant_cfg = BitsAndBytesConfig(
    load_in_4bit=True, 
    bnb_4bit_compute_dtype=torch.float16
)

vlm_proc = AutoProcessor.from_pretrained(Config.vlm_id)

vlm_judger = Qwen3VLForConditionalGeneration.from_pretrained(
    Config.vlm_id, 
    quantization_config=quant_cfg, 
    device_map="auto",
    # attn_implementation="flash_attention_2" 
)
vlm_judger.eval()
print("✅ VLM giám khảo Qwen3 sẵn sàng.")

def judge_trajectory(frames, env_reward, n_samples=10):
    """Chấm điểm 1-10 dựa trên reward môi trường + hình ảnh quỹ đạo."""
    idx = np.linspace(0, len(frames)-1, n_samples, dtype=int)
    imgs = [Image.fromarray(frames[i]) for i in idx]

    # KHẮC PHỤC LỖI CÚ PHÁP: Định nghĩa prompt_text ra ngoài
    prompt_text = (
        "You are an expert Robotic Manipulation Judge. Your task is to evaluate a 'PushT' trajectory "
        "where a robot must align a movable block with a fixed target.\n\n"
        
        "### Scene Identification:\n"
        "- Robot: The small blue circular point (end-effector).\n"
        "- Movable Object: The gray T-shaped block.\n"
        "- Goal: The fixed green T-shaped area.\n\n"
        
        "### Task Objective:\n"
        "The robot must contact the gray T-block and push it until it overlaps as perfectly as possible "
        "with the green T-shaped target. This is a non-prehensile pushing task (no grasping).\n\n"
        
        f"### Evaluation Data:\n"
        f"1. Environment Reward: {env_reward:.3f} (This represents the Intersection over Union - IoU. 1.000 is perfect overlap).\n"
        "2. Visual Sequence: A series of frames showing the pushing process.\n\n"
        
        "### Evaluation Criteria:\n"
        "1. Pushing Strategy: Did the blue robot point make contact with the gray block at effective points to control both its position and rotation?\n"
        "2. Path Efficiency: Is the movement towards the green target direct, or is there unnecessary wandering/jittering?\n"
        "3. Final Alignment: How well does the gray block overlap with the green target at the end? (Use the reward signal to confirm your visual judgment).\n\n"
        
        "### Scoring Rubric (1-10):\n"
        "- [1-3] Failure: The robot missed the block, pushed it away from the target, or barely moved it.\n"
        "- [4-6] Partial Success: The block was moved toward the target but ended with very low overlap or in the wrong orientation.\n"
        "- [7-9] Good Execution: The block is mostly overlapping with the green target, though there may be minor misalignment or slightly shaky movement.\n"
        "- [10] Perfect: The gray block is perfectly aligned/centered over the green target with a smooth, efficient trajectory.\n\n"
        
        "### Output Format:\n"
        "Provide a brief reasoning, then output the final score inside the tags: <SCORE>N</SCORE>."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video", 
                    "video": imgs  
                },
                {
                    "type": "text", 
                    "text": prompt_text
                },
            ]
        }
    ]

    inputs = vlm_proc.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    
    inputs = inputs.to(vlm_judger.device)

    # KHẮC PHỤC LỖI LOGIC: Tăng max_new_tokens lên 1024 để model "Thinking" có đủ không gian tư duy
    with torch.no_grad():
        generated_ids = vlm_judger.generate(**inputs, max_new_tokens=4096)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    ans = vlm_proc.batch_decode(
        generated_ids_trimmed, 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=False
    )[0]

    # In ra câu trả lời của model để debug quá trình "think" (có thể comment lại sau khi code chạy ổn định)
    print(f"--- VLM Output ---\n{ans}\n------------------")

    m = re.search(r"<SCORE>\s*([0-9]+)\s*</SCORE>", ans)
    return min(max(int(m.group(1)) if m else 1, 1), 10)

# ---------- Vòng lặp tự tiến hoá: 100 vòng ----------
import matplotlib.pyplot as plt

def show_trajectory(frames, round_idx, env_idx, score):
    idx = np.linspace(0, len(frames)-1, 4, dtype=int)
    fig, axes = plt.subplots(1,4, figsize=(10,2.5))
    for ax, i in zip(axes, idx):
        ax.imshow(frames[i]); ax.axis("off")
    plt.suptitle(f"Vòng {round_idx} | Env {env_idx} | Score {score}/10", fontsize=10)
    plt.tight_layout(); plt.show()

D_silver = []
D_active = list(D_seed)
opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, supertiny.parameters()), lr=Config.bc_lr)
mse = nn.MSELoss()

print("="*60)
print(f"BẮT ĐẦU {Config.n_rounds} VÒNG TỰ TIẾN HOÁ")
print("="*60)

for round_i in range(1, Config.n_rounds+1):
    # ---- 1 epoch huấn luyện SuperTiny trên D_active hiện tại ----
    am, as_, sm, ss_ = get_stats(D_active)
    loader = DataLoader(RobotDataset(D_active, am, as_, sm, ss_),
                        batch_size=min(8,len(D_active)), shuffle=True)
    supertiny.train()
    ep_loss = 0.0
    for imgs, sts, txts, acts in loader:
        imgs,sts,acts = imgs.to(Config.device), sts.to(Config.device), acts.to(Config.device)
        opt.zero_grad()
        loss = mse(supertiny(imgs, sts, tokenize(txts)), acts)
        loss.backward(); opt.step()
        ep_loss += loss.item()
    ep_loss /= len(loader)

    # ---- thử nghiệm trên 10 môi trường ảo ----
    noise = max(Config.noise_min, Config.noise_init * (Config.noise_decay ** round_i))
    accepted = 0
    for env_i in range(Config.n_envs):
        frames, traj, env_reward = run_rollout(supertiny, am, as_, sm, ss_, noise_scale=noise)
        score = judge_trajectory(frames, env_reward)
        accept = score >= Config.vlm_thresh

        if round_i % 10 == 0 and env_i == 0:   # in quỹ đạo theo dõi định kỳ
            show_trajectory(frames, round_i, env_i, score)

        if accept:
            accepted += 1
            acts_np = np.stack([t["action"] for t in traj])
            for t_i in range(0, len(traj)-Config.chunk_size, 4):
                s = {"image": traj[t_i]["image"], "state": traj[t_i]["state"],
                     "text": Config.task_prompt,
                     "actions": torch.tensor(acts_np[t_i:t_i+Config.chunk_size], dtype=torch.float32)}
                D_silver.append(s); D_active.append(s)

    print(f"Vòng {round_i:3d}/{Config.n_rounds} | loss={ep_loss:.4f} | noise={noise:.2f} | "
          f"chấp nhận {accepted}/{Config.n_envs} | D_silver={len(D_silver)} | D_active={len(D_active)}")

torch.save(supertiny.state_dict(), "./supertiny_weights.pth")
print(f"\n✅ Hoàn tất {Config.n_rounds} vòng tiến hoá. Đã lưu supertiny_weights.pth")
print(f"   D_seed={len(D_seed)} | D_silver={len(D_silver)} | D_active={len(D_active)}")


# ---------- SmolVLA: target model nhỏ gọn cho bài toán PushT ----------
class SmolVLA(nn.Module):
    def __init__(self, action_dim=2, chunk_size=16, hidden=256):
        super().__init__()
        self.vis = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.vis.fc = nn.Identity()  # learnable, kích thước nhỏ phù hợp PushT

        self.txt = T5EncoderModel.from_pretrained("t5-small")
        for p in self.txt.parameters(): p.requires_grad = False

        self.state_enc = nn.Sequential(nn.Linear(2,64), nn.ReLU(), nn.Linear(64,hidden))
        self.vis_proj  = nn.Linear(512, hidden)
        self.txt_proj  = nn.Linear(512, hidden)

        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=hidden, nhead=4, batch_first=True), num_layers=3)
        self.queries = nn.Parameter(torch.randn(1, chunk_size, hidden))
        self.head    = nn.Linear(hidden, action_dim)

    def forward(self, img, state, txt_in):
        B = img.size(0)
        v = self.vis_proj(self.vis(img)).unsqueeze(1)
        with torch.no_grad():
            t = self.txt(**txt_in).last_hidden_state.mean(1)
        t = self.txt_proj(t).unsqueeze(1)
        s = self.state_enc(state).unsqueeze(1)
        mem = torch.cat([v,t,s], dim=1)
        return self.head(self.decoder(self.queries.expand(B,-1,-1), mem))

smolvla = SmolVLA().to(Config.device)
n_p = sum(p.numel() for p in smolvla.parameters() if p.requires_grad)
print(f"✅ SmolVLA sẵn sàng | tham số học được: {n_p:,}")


# ---------- Huấn luyện SmolVLA: đúng 1 epoch trên D_seed (10 mẫu gốc) + synthetic (D_silver) ----------
D_final = D_seed + D_silver
fam, fas, fsm, fss = get_stats(D_final)
loader = DataLoader(RobotDataset(D_final, fam, fas, fsm, fss),
                    batch_size=16, shuffle=True)
opt_smol = torch.optim.AdamW(filter(lambda p: p.requires_grad, smolvla.parameters()), lr=Config.fm_lr)

print(f"Huấn luyện SmolVLA 1 epoch trên {len(D_final)} mẫu (D_seed={len(D_seed)} + synthetic={len(D_silver)})...")
smolvla.train()
total_loss = 0.0
for imgs, sts, txts, acts in loader:
    imgs,sts,acts = imgs.to(Config.device), sts.to(Config.device), acts.to(Config.device)
    opt_smol.zero_grad()
    loss = mse(smolvla(imgs, sts, tokenize(txts)), acts)
    loss.backward(); opt_smol.step()
    total_loss += loss.item()

print(f"✅ SmolVLA loss epoch cuối: {total_loss/len(loader):.4f}")
torch.save(smolvla.state_dict(), "./smolvla_weights.pth")
torch.save({"fam": fam, "fas": fas, "fsm": fsm, "fss": fss}, "./smolvla_stats.pth")
print("✅ Đã lưu smolvla_weights.pth")
print("\n🎉 HOÀN TẤT TOÀN BỘ PIPELINE SEED2SCALE 🎉")
