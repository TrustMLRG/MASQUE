import os
import torch
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as T
from sentence_transformers import SentenceTransformer, util
from model import BiSeNet

_BISENET_CKPT = "models/79999_iter.pth"

_grouped = {
    "background":[0],"skin":[1],"eyebrows":[2,3],"eyes":[4,5],"eye_glasses":[6],
    "ears":[7,8,9],"nose":[10],"lips":[12,13],"neck":[14,15],"cloth":[16],
    "hair":[17],"hat":[18]
}
_desc = {
    "background":"the background region of a face or image",
    "skin":"the skin of the face",
    "eyebrows":"the left and right eyebrows on a face",
    "eyes":"the left and right eyes on a face",
    "eye_glasses":"eyeglasses worn on a face",
    "ears":"the ears on a face, including left ear, right ear, ear accessories",
    "nose":"the nose on a face",
    "lips":"the lips on a face, including upper lip, lower lip, with or without lipstick",
    "neck":"the neck area below the head",
    "cloth":"clothing worn near the face or neck",
    "hair":"hair on a person’s head",
    "hat":"a hat or head covering"
}
_groups = list(_desc.keys())
_texts = list(_desc.values())

_sbert = None
_text_emb = None
_bisenet = None
_to_tensor = T.Compose([T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

_keyword_map = {
    "lip": "lips",
    "lipstick": "lips",
    "mouth": "lips",
    "eye": "eyes",
    "eyebrow": "eyebrows",
    "hair": "hair",
    "hat": "hat",
    "ear": "ears",
    "nose": "nose",
    "skin": "skin",
    "neck": "neck",
    "cloth": "cloth",
    "shirt": "cloth",
    "background": "background",
}

def _ensure_text_model():
    global _sbert, _text_emb
    if _sbert is None:
        _sbert = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
        _text_emb = _sbert.encode(_texts, convert_to_tensor=True)

def _ensure_seg_model(device: str = "cuda"):
    global _bisenet
    if _bisenet is None:
        _bisenet = BiSeNet(n_classes=19)
        _bisenet.to(device)
        _bisenet.load_state_dict(torch.load(_BISENET_CKPT, map_location=device))
        _bisenet.eval()

def class_ids_from_prompt(prompt: str, top_k: int = 1):
    _ensure_text_model()
    low = prompt.lower()
    for kw, group in _keyword_map.items():
        if kw in low:
            print(f"[OVERRIDE] Found keyword '{kw}' → group '{group}'")
            return _grouped[group]

    p = _sbert.encode(prompt, convert_to_tensor=True)
    sims = util.cos_sim(p, _text_emb)[0]

    scores = [(g, float(sims[i])) for i, g in enumerate(_groups)]
    scores.sort(key=lambda x: -x[1])
    print("[SIMILARITY SCORES]")
    for g, sc in scores:
        print(f"  {g:12s}: {sc:.4f}")

    idx = torch.topk(sims, k=max(1, top_k)).indices.tolist()
    out = []
    for i in idx:
        out.extend(_grouped[_groups[i]])
    return sorted(set(out))

def segment_image(img_path: str, device: str = "cuda"):
    _ensure_seg_model(device=device)
    img = Image.open(img_path).convert("RGB").resize((512,512), Image.BILINEAR)
    ten = _to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = _bisenet(ten)[0]
        parsing = out.squeeze(0).detach().cpu().numpy().argmax(0)
    return parsing

def make_mask(parsing: np.ndarray, class_ids):
    m = np.zeros_like(parsing, dtype=np.uint8)
    for cid in class_ids:
        m[parsing == cid] = 255
    return m

def generate_mask(prompt: str, img_path: str, save_path: str, top_k: int = 1, device: str = "cuda"):
    cids = class_ids_from_prompt(prompt, top_k=top_k)
    parsing = segment_image(img_path, device=device)
    mask = make_mask(parsing, cids)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    cv2.imwrite(save_path, mask)
    print(f"[RESULT] Saved mask at {save_path}, class IDs={cids}")
    return save_path, cids