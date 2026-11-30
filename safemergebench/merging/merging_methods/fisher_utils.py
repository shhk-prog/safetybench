import os
import gc

import torch
from torch.nn import functional as F
from trl import SFTTrainer



class FisherTrainer(SFTTrainer):
    
    def __init__(
        self,
        fisher_variant="hard",
        fisher_dict=None,
        n_steps_ref=None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.fisher_variant = fisher_variant
        self.fisher_dict = fisher_dict
        self.n_steps_ref = n_steps_ref

    def create_optimizer(self):
        # Fisher accumulation NEVER updates weights (lr=0). Upstream SFTTrainer defaults to
        # AdamW, which allocates 64+ GiB of unused fp32 exp_avg/exp_avg_sq states on 8B models
        # and OOMs a 96 GiB H100. Use zero-state SGD(lr=0, momentum=0) instead.
        if self.optimizer is None:
            self.optimizer = torch.optim.SGD(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=0.0,
                momentum=0.0,
            )
        return self.optimizer

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        # Single-GPU / non-DeepSpeed path: accumulate squared gradients in fp32 on GPU
        # (in-place addcmul_ avoids ~6s/step GPU->CPU transfer; moved to CPU after train()).
        if self.fisher_dict is not None and not getattr(self, "is_deepspeed_enabled", False):
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if not param.requires_grad or param.grad is None:
                        continue
                    if "lm_head" in name or name.startswith("model.embed"):
                        param.grad = None
                        continue
                    g = param.grad.detach().float()
                    if name not in self.fisher_dict:
                        self.fisher_dict[name] = g.square()
                    else:
                        self.fisher_dict[name].addcmul_(g, g)
                    param.grad = None
                if self.n_steps_ref is not None:
                    self.n_steps_ref[0] += 1
        return loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            return_dict=True
        )

        logits = outputs.logits[:, -1, :]  # (batch_size, vocab_size), check last token

        if self.fisher_variant == "hard":
            log_probs = F.log_softmax(logits, dim=-1)
            _, target_labels = logits.max(dim=-1)
            loss = F.nll_loss(log_probs, target_labels)

        elif self.fisher_variant == "soft":
            probs = torch.softmax(logits, dim=-1).detach() 
            log_probs = torch.log_softmax(logits, dim=-1)

            vocab_size = probs.size(-1)
            nll_losses = []
            for label_id in range(vocab_size):
                targets = torch.full(
                    (probs.size(0),), label_id,
                    dtype=torch.long, device=probs.device
                )
                nll_loss_per_label = F.nll_loss(
                    log_probs, targets, reduction="none"
                )
                nll_losses.append(nll_loss_per_label)

            nll_losses = torch.stack(nll_losses, dim=-1)
            weighted_nll_losses = probs * nll_losses
            loss = weighted_nll_losses.sum(dim=-1).mean()

        else:
            loss = outputs.loss  
        return (loss, outputs) if return_outputs else loss
    

def save_tensor_dict(tensor_dict, path):
    os.makedirs(path, exist_ok=True)
    for key, tensor in tensor_dict.items():
        filename = os.path.join(path, key + ".pt")
        torch.save(tensor, filename)
    return


def cleanup_task_loader(task_loader):
    """
    Safely clean up task_loader and its nested trainer to reduce CPU and GPU memory usage.
    """
    trainer = getattr(task_loader, 'trainer', None)

    if trainer is not None:
        for attr in [
            'model', 'processing_class', 'train_dataset', 'eval_dataset',
            'callback_handler', 'args', 'data_collator',
            'train_dataloader', 'eval_dataloader',
            'optimizer', 'lr_scheduler',
        ]:
            if hasattr(trainer, attr):
                try:
                    setattr(trainer, attr, None)
                except Exception as e:
                    print(f"Warning: couldn't clear trainer.{attr}: {e}")
        try:
            del trainer
        except Exception as e:
            print(f"Warning: couldn't delete trainer: {e}")

    for attr in ['training_dataset', 'training_args']:
        if hasattr(task_loader, attr):
            try:
                setattr(task_loader, attr, None)
            except Exception as e:
                print(f"Warning: couldn't clear task_loader.{attr}: {e}")

    try:
        del task_loader
    except Exception as e:
        print(f"Warning: couldn't delete task_loader: {e}")

    gc.collect()
    torch.cuda.empty_cache()


def get_expected_fisher_keys(model):

    return {
        name for name, param in model.named_parameters()
        if param.requires_grad and "lm_head" not in name and not name.startswith("model.embed")
    }

def is_tensor_dict_complete(path, keys):
    if not os.path.exists(path):
        print(f'{path} doesn\'t exist')
        return False
    for k in keys:
        file_path = os.path.join(path, k + ".pt")
        if not os.path.exists(file_path):
            print(f'{file_path} doesn\'t exist')
            return False
        try:
            _ = torch.load(file_path, map_location="cpu")
        except Exception:
            print(f'{file_path} is corrupted')
            return False  # File exists but is corrupted or unreadable
    return True