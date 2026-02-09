import math

from torch.optim.lr_scheduler import LambdaLR

class WarmupCosineSchedule(LambdaLR):
    def __init__(
        self,
        optimizer,
        warmup_steps,
        start_lr,
        ref_lr,
        T_max,
        last_epoch=-1,
        final_lr=1e-6
    ):
        self.optimizer = optimizer
        self.start_lr = start_lr
        self.ref_lr = ref_lr
        self.final_lr = final_lr
        self.warmup_steps = warmup_steps
        self.T_max = T_max - warmup_steps
        super().__init__(optimizer, self.lr_lambda, last_epoch)

    def lr_lambda(self, last_epoch):
        if last_epoch < self.warmup_steps:
            progress = float(last_epoch) / float(max(1, self.warmup_steps))
            return self.start_lr + progress * (self.ref_lr - self.start_lr)

        progress = float(last_epoch - self.warmup_steps) / float(max(1, self.T_max - self.warmup_steps))

        return max(self.final_lr,
                         self.final_lr + (self.ref_lr - self.final_lr) * 0.5 * (1. + math.cos(math.pi * progress)))

    def get_lr(self):
        current_lr = [lmbda(self.last_epoch) for lmbda in self.lr_lambdas]
        
        return current_lr