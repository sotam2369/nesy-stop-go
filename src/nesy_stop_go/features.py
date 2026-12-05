"""Image-to-concepts path matching the reviewed checkpoint."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
from .curb import CurbFeatures
from .network import CleanConceptNet, DepthCycleConcepts, CONCEPT_NAMES
from .detector import detect_variants, detect_with_full_probs

class Perception:
    def __init__(self, weights, device='auto', verify=True, signal_tiles=True, use_spatial_curb=False):
        weights = Path(weights)
        manifest_path = weights/'manifest.json'
        manifest = json.loads(manifest_path.read_text()) if verify or manifest_path.exists() else {}
        if verify:
            for name, info in manifest['files'].items():
                if hashlib.sha256((weights/name).read_bytes()).hexdigest() != info['sha256']:
                    raise ValueError(f'Weight checksum mismatch: {name}')
        if device == 'auto':
            # Prefer the GPU available on each supported platform. In particular,
            # macOS Apple Silicon exposes its GPU through MPS rather than CUDA.
            if torch.cuda.is_available():
                device = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        self.device = torch.device(device)
        from ultralytics import YOLO
        try:
            self.detector = YOLO(str(weights/'detector.pt'))
        except Exception:
            _orig_load = torch.load
            torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, 'weights_only': kw.get('weights_only', False)})
            try:
                self.detector = YOLO(str(weights/'detector.pt'))
            finally:
                torch.load = _orig_load
        self.signal_tiles = signal_tiles
        self.encoder = resnet18(weights=None)
        self.encoder.load_state_dict(torch.load(weights/'resnet18.pt', map_location='cpu', weights_only=True))
        self.encoder.fc = nn.Identity()
        self.encoder.to(self.device).eval()
        self.model = DepthCycleConcepts().to(self.device).eval()
        self.model.load_state_dict(torch.load(weights/'concepts.pt', map_location='cpu', weights_only=True)['state'])
        self.v2_model = None
        if (weights/'v2_concepts.pt').exists():
            self.detector.model.to(self.device).eval()
            self.v2_model = CleanConceptNet(None).to(self.device).eval()
            self.v2_model.load_state_dict(torch.load(weights/'v2_concepts.pt', map_location='cpu', weights_only=True)['state'])
            self.depth_student = self.model.live_depth.depth_student.to(self.device).eval()
            self.class_name_to_yolo_id = {name: int(idx) for idx, name in self.detector.names.items()}
            self.curb = None
        else:
            self.curb = CurbFeatures().to(self.device).eval()
            self.curb.load_state_dict(torch.load(weights/'curb.pt', map_location='cpu', weights_only=True)['state'])
        self.spatial_curb = manifest.get('spatial_curb') if use_spatial_curb else None
        if self.spatial_curb:
            if self.spatial_curb['feature_source'] != 'depth_anything_v2_vits':
                raise ValueError('Unsupported spatial curb encoder')
            if verify and not {'curb_encoder.pt', 'curb_spatial.pt'} <= manifest['files'].keys():
                raise ValueError('Spatial curb weights must be covered by the checksum manifest')
            # Both modules are local, checksum-verified TorchScript artifacts.
            # Only the pretrained encoder is used; no depth decoder runs here.
            # Its uneven patch pooling is unsupported on MPS; run this branch
            # on CPU there, as for the legacy curb pooling fallback.
            self.spatial_device = torch.device('cpu') if self.device.type == 'mps' else self.device
            self.curb_encoder = torch.jit.load(str(weights/'curb_encoder.pt'), map_location=self.spatial_device).eval()
            self.curb_spatial_head = torch.jit.load(str(weights/'curb_spatial.pt'), map_location=self.spatial_device).eval()
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]

    def _encode_input(self, images, size):
        array = np.stack([cv2.cvtColor(cv2.resize(im, size), cv2.COLOR_BGR2RGB).transpose(2, 0, 1) for im in images])
        return (torch.as_tensor(array, device=self.device).float()/255-self.mean)/self.std

    def warmup(self):
        """Compile fixed-shape inference paths before opening a live stream."""
        image = np.zeros((620, 960, 3), dtype=np.uint8)
        for _ in range(3):
            self(image)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def _infer_v2(self, image):
        h, w = image.shape[:2]
        ds = detect_with_full_probs(self.detector, image, self.class_name_to_yolo_id, str(self.device), tiles=self.signal_tiles)
        sig_crop_np = np.zeros((32, 32, 3), dtype=np.uint8)
        if ds:
            g8 = np.zeros((len(ds), 8), dtype=np.float32)
            g10 = np.zeros((len(ds), 10), dtype=np.float32)
            meta2 = np.zeros((len(ds), 2), dtype=np.float32)
            probs20 = np.zeros((len(ds), 20), dtype=np.float32)
            patches = []
            for k, d in enumerate(ds):
                x1, y1, x2, y2 = d['xyxy']
                bw, bh = max(0., x2 - x1), max(0., y2 - y1)
                cx, cy = (x1 + x2) / 2., (y1 + y2) / 2.
                g8[k] = [d['confidence'], cx/w, cy/h, bw/w, bh/h, (bw*bh)/(w*h), y2/h, 1. - 2.*abs(cx/w - .5)]
                g10[k] = [x1/w, y1/h, x2/w, y2/h, cx/w, cy/h, bw/w, bh/h, (bw*bh)/(w*h), 1. - 2.*abs(cx/w - .5)]
                meta2[k] = [d['confidence'], d['is_tile']]
                probs20[k] = d['probs20']
                patch = image[max(0, int(y1)):min(h, int(np.ceil(y2))), max(0, int(x1)):min(w, int(np.ceil(x2)))]
                patches.append(patch if patch.size else np.zeros((16, 16, 3), np.uint8))

            sig_cands = [d for d in ds if d['class_id'] in (12, 13)]
            if sig_cands:
                best_sig = max(sig_cands, key=lambda x: x['confidence'])
                sx1, sy1, sx2, sy2 = best_sig['xyxy']
                spatch = image[max(0, int(sy1)-2):min(h, int(np.ceil(sy2))+2), max(0, int(sx1)-2):min(w, int(np.ceil(sx2))+2)]
                if spatch.size > 0:
                    sig_crop_np = cv2.cvtColor(cv2.resize(spatch, (32, 32), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

            crops = torch.cat([self.encoder(self._encode_input(patches[j:j+32], (112, 112))) for j in range(0, len(patches), 32)])
            near = image[int(.4*h):, int(.2*w):int(.8*w)]
            f_vis = self.encoder(self._encode_input([image, near], (224, 224)))
            scene = f_vis.reshape(1, -1)
            cls_t = torch.tensor([d['class_id'] for d in ds], dtype=torch.long, device=self.device)[None]
            g_t = torch.as_tensor(g8, device=self.device)[None]
            d_pred = self.depth_student(g_t, crops[None], cls_t, scene)
            d_m = self.depth_student.depth_m(d_pred)[0].cpu().numpy().astype(np.float32)
            d_raw = d_pred[0].cpu().numpy().astype(np.float32)
            depth3 = np.stack([d_m, d_raw[:, 0], d_raw[:, 1]], axis=1)
            for k, box in enumerate(ds):
                box['depth_m'] = float(d_m[k])
            feat35 = np.concatenate([g10, meta2, probs20, depth3], axis=1).astype(np.float32)
            boxes_t = torch.from_numpy(feat35).to(self.device)[None]
            mask_t = torch.ones((1, len(ds)), dtype=torch.bool, device=self.device)
        else:
            boxes_t = torch.zeros((1, 0, 35), dtype=torch.float32, device=self.device)
            cls_t = torch.zeros((1, 0), dtype=torch.long, device=self.device)
            mask_t = torch.zeros((1, 0), dtype=torch.bool, device=self.device)

        rgb = cv2.cvtColor(cv2.resize(image, (320, 224)), cv2.COLOR_BGR2RGB)
        ground = cv2.resize(rgb[int(.40*rgb.shape[0]):, :], (320, 224), interpolation=cv2.INTER_LINEAR)
        arr = np.stack([rgb.transpose(2, 0, 1), ground.transpose(2, 0, 1)])
        tens = (torch.as_tensor(arr, device=self.device).float()/255-self.mean)/self.std
        sc_t = (torch.as_tensor(sig_crop_np.transpose(2, 0, 1)[None], device=self.device).float()/255-self.mean)/self.std
        logits, _ = self.v2_model(tens[:1], tens[1:], boxes_t, cls_t, mask_t, sig_crops=sc_t)
        concepts = dict.fromkeys(CONCEPT_NAMES, 0.0)
        for k, v in logits.items():
            concepts[k] = float(torch.sigmoid(v[0]).item())
        evidence = {
            'signal_boxes': [d['xyxy'] for d in ds if d['class_id'] in (12, 13)],
            'line_near': any(d['class_id'] == 9 and d['confidence'] >= .15 and d['xyxy'][3]/h >= .92 for d in ds),
            'line_visible': any(d['class_id'] == 9 and d['confidence'] >= .15 for d in ds),
            'crosswalk': any(d['class_id'] == 10 and d['confidence'] >= .3 and d['xyxy'][3]/h >= .55 for d in ds),
            'static_object_in_path': 0.0,
        }
        return concepts, evidence, ds

    @torch.inference_mode()
    def __call__(self, image):
        if image is None or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16:
            raise ValueError('Expected a BGR image with three channels and at least 16x16 pixels')
        if self.v2_model is not None:
            return self._infer_v2(image)
        h, w = image.shape[:2]
        ds, g, masks = detect_variants(self.detector, image, device=str(self.device), tiles=self.signal_tiles)
        ix = np.flatnonzero(masks[2]); ds = [ds[k] for k in ix]; g = g[ix]
        classes = np.array([d['class_id'] for d in ds], np.int64)
        keep = []
        for k in range(20):
            ids = np.flatnonzero(classes == k)
            keep.extend(ids[np.argsort(-g[ids, 0])[:5]])
        ds = [ds[k] for k in keep]; g = g[keep]; classes = classes[keep]
        patches = []
        for d in ds:
            x1, y1, x2, y2 = d['xyxy']
            patch = image[max(0, int(y1)):min(h, int(np.ceil(y2))), max(0, int(x1)):min(w, int(np.ceil(x2)))]
            patches.append(patch if patch.size else np.zeros((16, 16, 3), np.uint8))
        crops = torch.cat([self.encoder(self._encode_input(patches[k:k+32], (112, 112))) for k in range(0, len(patches), 32)]) if patches else torch.zeros((0, 512), device=self.device)
        ground = image[int(.4*h):, :]; near = image[int(.4*h):, int(.2*w):int(.8*w)]
        f = self.encoder(self._encode_input([image, near, ground], (224, 224)))
        tokens = np.zeros((20, 6), np.float32)
        for k in range(20):
            gg = g[classes == k]
            if len(gg): tokens[k] = np.r_[gg[:, 0].sum(), (gg[:, :5]*gg[:, 0, None]).sum(0)/max(gg[:, 0].sum(), 1e-6)]
        visual = torch.cat([f.flatten(), torch.as_tensor(tokens.flatten(), device=self.device)])[None]
        scene = f[:2].reshape(1, -1)
        pair = self._encode_input([image, ground], (320, 224))
        cf, cp = self.curb(pair[:1], pair[1:])
        gg = torch.zeros((1, 100, 8), device=self.device)
        cc = torch.zeros((1, 100, 512), device=self.device)
        cl = torch.zeros((1, 100), device=self.device, dtype=torch.long)
        if len(g):
            gg[0, :len(g)] = torch.as_tensor(g, device=self.device)
            # Experimental caches quantized crop tokens to float16 before model input.
            cc[0, :len(g)] = crops.half().float()
            cl[0, :len(g)] = torch.as_tensor(classes, device=self.device)
        base = torch.zeros((1, 6), device=self.device); static = torch.zeros(1, device=self.device)
        values, depth, _, static_atom = self.model(visual, cf, cp, base, static, gg, cl, cc, scene, return_static=True)
        if self.spatial_curb:
            spatial_pair = self._encode_input([image, ground], (322, 224)).to(self.spatial_device)
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.spatial_device.type == 'cuda'):
                spatial = self.curb_encoder(spatial_pair)
            # Match the feature-cache precision used during training. The head
            # predicts a concept logit, never an action or a rule override.
            logit = self.curb_spatial_head(spatial.half().float()[None])
            values[:, 3] = torch.sigmoid(logit).to(values.device)
        concepts = dict(zip(CONCEPT_NAMES, values[0].cpu().tolist()))
        metres = torch.expm1(depth[0, :, 0]*np.log(81)).cpu().tolist()
        for k, box in enumerate(ds): box['depth_m'] = metres[k]
        evidence = {
            'signal_boxes': [d['xyxy'] for d in ds if d['class_id'] in (12, 13)],
            'line_near': any(d['class_id'] == 9 and d['confidence'] >= .15 and d['xyxy'][3]/h >= .92 for d in ds),
            'line_visible': any(d['class_id'] == 9 and d['confidence'] >= .15 for d in ds),
            'crosswalk': any(d['class_id'] == 10 and d['confidence'] >= .3 and d['xyxy'][3]/h >= .55 for d in ds),
            'static_object_in_path': float(static_atom[0]),
        }
        return concepts, evidence, ds
