import os, math, torch
import torch.nn as nn
import numpy as np
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
from transformers import T5EncoderModel, T5Tokenizer
import gymnasium as gym
import gym_pusht
from PIL import Image
import imageio

os.environ["CUDA_VISIBLE_DEVICES"] = '1'

# ---------- Cấu hình ----------
class Config:
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    chunk_size  = 16
    img_size    = (224, 224)
    task_prompt = "The robot must contact the gray T-block and push it until it overlaps as perfectly as possible with the green T-shaped target."

print(f"✅ Thiết bị: {Config.device}")

# ---------- Khởi tạo Tokenizer & Transform ----------
tokenizer = T5Tokenizer.from_pretrained("t5-small", legacy=False)
def tokenize(texts):
    return tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(Config.device)

transform = T.Compose([T.Resize(Config.img_size, antialias=True)])

# ---------- Định nghĩa Model (Giống hệt lúc Train) ----------
class SmolVLA(nn.Module):
    def __init__(self, action_dim=2, chunk_size=16, hidden=256):
        super().__init__()
        self.vis = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.vis.fc = nn.Identity()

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

# ---------- Khởi tạo và Load Checkpoint ----------
print("Đang load mô hình SmolVLA...")
model = SmolVLA().to(Config.device)
model.load_state_dict(torch.load("./model/smolvla_weights.pth", map_location=Config.device))
model.eval()

# Load Normalization Stats
if os.path.exists("./model/smolvla_stats.pth"):
    stats = torch.load("./model/smolvla_stats.pth", map_location=Config.device)
    fam, fas, fsm, fss = stats["fam"], stats["fas"], stats["fsm"], stats["fss"]
    print("✅ Đã load normalization stats thành công.")
else:
    raise FileNotFoundError("Không tìm thấy smolvla_stats.pth! Hãy thêm đoạn code lưu stats vào s2c.py và train lại.")

fam, fas, fsm, fss = fam.to(Config.device), fas.to(Config.device), fsm.to(Config.device), fss.to(Config.device)
txt_in = tokenize([Config.task_prompt])

# ---------- Hàm Test 1 Episode ----------
def test_episode(env_seed=None, max_steps=300):
    env = gym.make("gym_pusht/PushT-v0", render_mode="rgb_array")
    obs, _ = env.reset(seed=env_seed)
    
    frames = []
    buffer = {}
    total_reward = 0.0

    for step in range(max_steps):
        frame = env.render()
        frames.append(frame)
        
        # Tiền xử lý Ảnh
        img_pil = Image.fromarray(frame)
        img_t = transform(T.ToTensor()(img_pil)).unsqueeze(0).to(Config.device)
        
        # Tiền xử lý State
        st = torch.tensor(obs[:2], dtype=torch.float32).unsqueeze(0).to(Config.device)
        st_n = (st - fsm) / fss
        
        # Suy luận (Inference)
        with torch.no_grad():
            pred_n = model(img_t, st_n, txt_in).squeeze(0)
        
        # Giải chuẩn hoá Actions (Denormalize)
        pred_px = pred_n * fas + fam

        # Kỹ thuật Temporal Ensembling (Action Chunking)
        for i in range(Config.chunk_size):
            w = math.exp(-0.15 * i)
            buffer.setdefault(step + i, []).append((pred_px[i].cpu().numpy(), w))
            
        preds = buffer.pop(step, [(pred_px[0].cpu().numpy(), 1.0)])
        action = sum(p[0]*p[1] for p in preds) / sum(p[1] for p in preds)

        # Thực thi hành động vào mô phỏng
        obs, rew, term, trunc, _ = env.step(action)
        total_reward += rew
        
        if term or trunc:
            frames.append(env.render())
            break
            
    env.close()
    return frames, total_reward

# ---------- Vòng lặp Kiểm thử ----------
if __name__ == "__main__":
    n_test_episodes = 5
    os.makedirs("test_results", exist_ok=True)
    
    print("\n🚀 Bắt đầu quá trình test...")
    for i in range(n_test_episodes):
        seed = np.random.randint(0, 100000)
        print(f"Đang chạy Episode {i+1}/{n_test_episodes} (Seed: {seed})...")
        
        frames, reward = test_episode(env_seed=seed)
        print(f"   => Mức độ hoàn thành (Reward/IoU): {reward:.3f}")
        
        # Lưu lại Video/GIF quá trình chạy để bạn có thể xem lại
        save_path = f"test_results/smolvla_ep{i+1}_reward{reward:.2f}.gif"
        imageio.mimsave(save_path, frames, fps=15)
        print(f"   => Đã lưu clip tại: {save_path}")
        
    print("\n🎉 Đã test xong! Hãy mở thư mục 'test_results' để xem robot của bạn di chuyển.")