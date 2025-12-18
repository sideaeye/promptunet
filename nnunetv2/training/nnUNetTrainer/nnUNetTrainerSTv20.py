import os
import torch
import torch.nn as nn
from torch.functional import F
from monai.losses import DiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.PromptNet.STv20_3D import DualStreamSegModel3D
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


class nnUNetTrainerSTv20(nnUNetTrainer):
    def __init__(
            self,
            plans: dict,
            configuration: str,
            fold: int,
            dataset_json: dict,
            unpack_dataset: bool = True,
            device: torch.device = torch.device('cuda')
    ):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)

        self.rampup_epochs = 120
        self.grad_scaler = None
        self.initial_lr = 1e-3
        self.weight_decay = 3e-5
        self.distill_weight = 0.5
        self.noise_std = 0.05
        self.ema_decay = 0.9995
        self.base_threshold = 0.3
        self.final_threshold = 0.7
        self.best_epochs = 0

        self.dice_loss = DiceLoss(to_onehot_y=True, softmax=True)

        self.teacher_network = DualStreamSegModel3D(deep_supervision=True).to(device)
        self.teacher_network.eval()
        for p in self.teacher_network.parameters():
            p.requires_grad = False

    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   dataset_json,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels,
                                   enable_deep_supervision: bool = False) -> nn.Module:
        return DualStreamSegModel3D(deep_supervision=enable_deep_supervision)

    def get_rampup_weight(self):
        min_ratio = 0.01
        if self.current_epoch >= self.rampup_epochs:
            return self.distill_weight
        phase = self.current_epoch / self.rampup_epochs
        ramp = float(torch.exp(torch.tensor(-5 * (1 - phase) ** 2)).item())
        return self.distill_weight * (min_ratio + (1 - min_ratio) * ramp)

    def get_dynamic_threshold(self, current_epoch=0):
        if current_epoch >= 10:
            return self.base_threshold
        phase = current_epoch / 100
        return self.base_threshold + (self.final_threshold - self.base_threshold) * phase

    def update_teacher_network(self):
        for t_param, s_param in zip(self.teacher_network.parameters(), self.network.parameters()):
            t_param.data.mul_(self.ema_decay).add_(s_param.data * (1 - self.ema_decay))

    def initialize_teacher(self):
        self.teacher_network.load_state_dict(self.network.state_dict())
        for p in self.teacher_network.parameters():
            p.requires_grad = False
        self.teacher_network.eval()

    def initialize_teacher_from_best(self):
        best_ckpt_path = os.path.join(self.output_folder, "checkpoint_best.pth")
        if not os.path.isfile(best_ckpt_path):
            return
        checkpoint = torch.load(best_ckpt_path, map_location=self.device)
        new_state_dict = {}
        for k, value in checkpoint['network_weights'].items():
            key = k[7:] if k.startswith('module.') else k
            new_state_dict[key] = value
        self.teacher_network.load_state_dict(new_state_dict, strict=False)
        for p in self.teacher_network.parameters():
            p.requires_grad = False
        self.teacher_network.eval()

    def train_step(self, batch_labeled, batch_unlabeled):
        data = batch_labeled['data'].to(self.device)
        target = batch_labeled['target']
        if isinstance(target, list):
            target = [t.to(self.device) for t in target]
        else:
            target = target.to(self.device)

        unlabeled_data = batch_unlabeled['data']
        if unlabeled_data is not None:
            unlabeled_data = unlabeled_data.to(self.device)

        self.optimizer.zero_grad(set_to_none=True)

        if 29 <= self.current_epoch != self.best_epochs:
            self.initialize_teacher_from_best()
            self.best_epochs = self.current_epoch

        if self.current_epoch < 50:
            student_output = self.network(data)
            supervised_loss = self.loss(student_output, target) + 1
            supervised_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
            return {'loss': supervised_loss.detach().cpu().item()}

        student_output = self.network(data)
        supervised_loss = self.loss(student_output, target) + 1

        mse_loss = torch.tensor(0.0, device=self.device)
        pseudo_label_loss = torch.tensor(0.0, device=self.device)

        if unlabeled_data is not None and unlabeled_data.size(0) > 0:
            noise = torch.randn_like(unlabeled_data) * self.noise_std
            student_full_pred = self.network(unlabeled_data + noise)
            student_pred = student_full_pred[0]
            p_student = F.softmax(student_pred, dim=1)

            with torch.no_grad():
                teacher_full_pred = self.teacher_network(unlabeled_data)
                teacher_pred = teacher_full_pred[0]
                pseudo_labels = torch.argmax(teacher_pred, dim=1).unsqueeze(1)
                p_teacher = F.softmax(teacher_pred, dim=1)
                conf_thresh = self.get_dynamic_threshold(self.current_epoch)
                confidence, _ = torch.max(p_teacher, dim=1, keepdim=True)
                mask = (confidence > conf_thresh).float()

            mse_map = (p_student - p_teacher) ** 2
            mse_loss = (mse_map * mask).sum() / (mask.sum() + 1e-6)
            pseudo_label_loss = self.dice_loss(student_pred, pseudo_labels)

        ramp = self.get_rampup_weight()
        unsupervised_loss = 0.5 * (pseudo_label_loss + mse_loss) * ramp
        total_loss = supervised_loss + unsupervised_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
        self.optimizer.step()
        self.update_teacher_network()

        return {'loss': total_loss.detach().cpu().item()}
