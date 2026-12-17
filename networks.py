"""
Python module to store the Neural Network architectures
"""

import math

# Pytorch
import torch
import torch.nn as nn
import torch.nn.functional as F


## Helpers
def make_score_network(config, forward_sde, data_shape):
    """
    Since I want to compare NN architectures I wanted to use one factory

    1) MLP / Feed Forward NN
    2) ResNet
    3) UNET
    """
    if config.score_model == "mlp":
        return ScoreMLP(
            forward_sde=forward_sde,
            data_shape=data_shape,
            hidden_dim=config.hidden_dim,
            depth=config.depth,
        )

    if config.score_model == "residual_mlp":
        return ResidualScoreNetwork(
            forward_sde=forward_sde,
            data_shape=data_shape,
            hidden_dim=config.hidden_dim,
            depth=config.depth,
        )

    if config.score_model == "unet":
        if data_shape != (1, 28, 28):
            raise ValueError(
                "The U-Net currently only supports MNIST-shaped "
                "data_shape=(1, 28, 28)."
            )
        return SmallUNet(
            forward_sde=forward_sde,
            base_channels=config.hidden_dim,
        )

    raise ValueError(f"Unknown score model: {config.score_model}")





def parameter_counter(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in a NN
    """
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{model.__class__.__name__}: {n_parameters:,} parameters")
    return n_parameters



## Neural Networks
# MLP
# ResNet
# UNET


## MLP
class ScoreMLP(nn.Module):
    """
    approximate score s_{theta} by NN
    s_{theta} : R^{data_dim} times [0,T] --> R^{data_dim}
    """
    def __init__(self,
                 forward_sde,
                 data_shape: tuple,
                 hidden_dim:int = 50,
                 depth:int = 2):
        super().__init__()
        self.forward_sde = forward_sde
        self.hidden_dim = hidden_dim
        self.data_shape = tuple(data_shape)
        self.data_dim = data_dim = math.prod(self.data_shape)
        self.depth = depth


        layers = [
            nn.Linear(data_dim + 1, hidden_dim),
            #nn.Tanh(),
            nn.SiLU(),
        ]

        for _ in range(depth - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                #nn.Tanh(),
                nn.SiLU(),
            ])

        layers.append(nn.Linear(hidden_dim, data_dim))
        self.net = nn.Sequential(*layers)


    def forward(self, x, t):
        """
        pass values through NN
        """
        output = self.net(torch.cat((x,t),dim=1))
        output = output / self.forward_sde.conditional_std(t)
        return output










# UNET

## in the paper they mention using a UNET architecture
# so I adapted a UNET from a previous ML course
class SmallUNet(nn.Module):
    """
    Small U-Net score model for MNIST
    Input: (B, 784) or (B, 1, 28, 28), Output: score of the same shape
    # need to increase the input channel by 1 for time
    # base_channels c sets the width: c, 2c, 4c, 8c, 16c
    """
    def __init__(self, forward_sde ,in_channels=1, out_channels=1,
                 base_channels=16):
        super(SmallUNet, self).__init__()
        self.forward_sde = forward_sde

        c = base_channels
        self.pd = 1
        self.enc1 = self.conv_block(in_channels + 1, c) # 2 blue arrow ## time
        self.pool1 = nn.MaxPool2d(2,2,0)             # red arrow / max pool 2x2

        self.enc2 = self.conv_block(c, 2*c)         # 2 blue arrow
        self.pool2 = nn.MaxPool2d(2,2,0)            # red arrow

        self.enc3 = self.conv_block(2*c, 4*c)        # 2 blue arrow
        self.pool3 = nn.MaxPool2d(2,2,0)            # red arrow

        self.enc4 = self.conv_block(4*c, 8*c)        # 2 blue arrow
        self.pool4 = nn.MaxPool2d(2,2,0)            # red arrow

        self.bot = self.conv_block(8*c, 16*c)       # bottom layer
        #self.pool_ = nn.MaxPool2d(2,2,0)

        self.up1  = self.up_conv_block(16*c, 8*c)   # first green arrow
        self.dec1 = self.conv_block(16*c, 8*c)      # 2 blue

        self.up2  = self.up_conv_block(8*c, 4*c)    # second green arrow
        self.dec2 = self.conv_block(8*c, 4*c)

        self.up3  = self.up_conv_block(4*c, 2*c)
        self.dec3 = self.conv_block(4*c, 2*c)

        self.up4  = self.up_conv_block(2*c, c)
        self.dec4 = self.conv_block(2*c, c)

        # turquoise arrow / conv 1x1
        self.last_conv = nn.Conv2d(c, out_channels, kernel_size=1)   # padding = 0

    # blue arrow / conv 3x4 Relu
    def conv_block(self,in_ch, out_ch):
        down_conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=self.pd),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=self.pd),
                nn.ReLU(inplace=True), )
        return  down_conv

    # green arrow / up conv 2x2
    def up_conv_block(self,in_ch,out_ch):
        up_conv = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch,kernel_size=2, stride = 2, padding = 0 ),  # pd = 0
            nn.ReLU(inplace = True),)
        return up_conv

    # Grey arrow / long skip connections
    def copy_and_crop(self,in_feat, out_feat):
        # in_feat = lhs of arrow
        # out_feat = rhs of arrow

        # pull dimensions
        _, _, H_in,  W_in = in_feat.shape   # B, 1, H, W
        _, _, H_out, W_out = out_feat.shape

        # difference of dimensions
        delta_h = (H_in - H_out) // 2   # midpoint
        delta_w = (W_in - W_out) //2

        in_feat = in_feat[
            :,:,  # B, 1
            delta_h : delta_h + H_out,  # crop h
            delta_w : delta_w + W_out]  # crop w
        copied = torch.cat([in_feat, out_feat], dim = 1)  # concat
        return copied


    def forward(self, x,t): # added t

        ### ADDED
        was_flat = x.ndim == 2

        if was_flat:
            x = x.reshape(-1, 1, 28, 28)

        batch_size = x.shape[0]

        # 28 -> 32 makes your four down/up blocks line up exactly.
        x = F.pad(x, (2, 2, 2, 2))

        std = self.forward_sde.conditional_std(t).clamp_min(1e-8)
        log_std = std.log()

        time_channel = log_std.reshape(batch_size, 1, 1, 1).expand(
            -1, 1, 32, 32
        )
        x = torch.cat([x, time_channel], dim=1)

        ###



        ### encoding layers
        # first conv block
        x1 = self.enc1(x)      # enc1 = self.enc1(x)  # 128 x 128 x 32 - see manuel
        x = self.pool1(x1)   # 1st down red

        # second conv  block
        x2 = self.enc2(x)
        x = self.pool2(x2)   # 2nd down red

        x3 = self.enc3(x)
        x = self.pool3(x3)  # 3rd down red

        x4 = self.enc4(x)
        x = self.pool4(x4)

        x =  self.bot(x)   # bottom layer / "Bottleneck"

        ### decoding layers
        x = self.up1(x)
        x = self.copy_and_crop(x4, x)  # up1  - x4
        x = self.dec1(x)

        x = self.up2(x)
        x = self.copy_and_crop(x3, x) # up2 - x3
        x = self.dec2(x)

        x = self.up3(x)
        x = self.copy_and_crop(x2, x) # up3 - x2
        x = self.dec3(x)

        x = self.up4(x)
        x = self.copy_and_crop(x1, x)  # up4 - x1
        x = self.dec4(x)

        #x = self.last_conv(x)
        ## ADDED a "head layer " to make it output a score
        score = self.last_conv(x)          # (B, 1, 32, 32)
        score = score[:, :, 2:-2, 2:-2]    # back to (B, 1, 28, 28)
        #score = score / std[:, :, None, None] ## fails for (B,)
        score = score / std.reshape(-1, 1, 1, 1)


        return  score.flatten(start_dim=1) if was_flat else score


# ResNet
class ResidualScoreNetwork(nn.Module):
    """
    Residual Neural Network
    """
    def __init__(
        self,
        forward_sde,
        data_shape,
        hidden_dim=64,
        depth=4,
    ):
        super().__init__()

        self.forward_sde = forward_sde
        data_dim = math.prod(data_shape)

        self.input_layer = nn.Sequential(
            nn.Linear(data_dim + 1, hidden_dim),
            nn.SiLU(),
        )

        self.residual_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(depth)
        ])

        self.output_layer = nn.Linear(hidden_dim, data_dim)

    def forward(self, x, t):
        h = self.input_layer(torch.cat([x, t], dim=1))

        for layer in self.residual_layers:
            h = h + layer(h)  # residual

        score = self.output_layer(h)
        return score / self.forward_sde.conditional_std(t)







class DigitClassifier(nn.Module):
    """
    Small CNN for MNIST
    In order to evaluate the generated samples we can bench mark against a classifier
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 x 28 -> 14 x 14

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14 x 14 -> 7 x 7
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),  # logits for digits 0, ..., 9
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:          # (B, 784)
            x = x.view(-1, 1, 28, 28)
        elif x.ndim == 3:        # (B, 28, 28)
            x = x.unsqueeze(1)

        return self.classifier(self.features(x))


@torch.no_grad()
def evaluate_classifier(classifier: DigitClassifier, data_loader, device):
    """
    Fraction of correct predictions

    The classifier is the measuring instrument for the MNIST samples,
    so its own held out accuracy has to be quoted alongside them.
    """
    classifier = classifier.to(device)
    classifier.eval()

    correct = 0
    total = 0

    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)
        correct += (classifier(images).argmax(dim=1) == labels).sum().item()
        total += len(labels)

    return correct / total


def train_digit_classifier(
    classifier: DigitClassifier,
    train_loader,
    device,
    epochs: int = 5,
    test_loader=None,
):
    """ using lr = 1e-3 """
    classifier = classifier.to(device)
    learning_rate = 1e-3
    optimiser = torch.optim.Adam(classifier.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        classifier.train()
        total_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimiser.zero_grad()
            logits = classifier(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimiser.step()

            total_loss += loss.item() * len(images)

        message = (f"Epoch {epoch + 1}/{epochs}: "
                   f"loss = {total_loss / len(train_loader.dataset):.4f}")

        if test_loader is not None:
            accuracy = evaluate_classifier(classifier, test_loader, device)
            message += f", test accuracy = {accuracy:.4f}"

        print(message)

    return classifier