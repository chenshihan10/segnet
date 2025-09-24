import torch.nn as nn


class SegNet(nn.Module):
    def __init__(self, num_classes):
        super(SegNet, self).__init__()

        # Encoder
        self.encoder_conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.encoder_bn1 = nn.BatchNorm2d(64)
        self.encoder_relu1 = nn.ReLU(inplace=True)
        self.encoder_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.encoder_bn2 = nn.BatchNorm2d(64)
        self.encoder_relu2 = nn.ReLU(inplace=True)
        self.encoder_pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)

        # Decoder
        self.decoder_unpool = nn.MaxUnpool2d(kernel_size=2, stride=2)
        self.decoder_conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.decoder_bn1 = nn.BatchNorm2d(64)
        self.decoder_relu1 = nn.ReLU(inplace=True)
        self.decoder_conv2 = nn.Conv2d(64, num_classes, kernel_size=3, padding=1)
        self.decoder_bn2 = nn.BatchNorm2d(num_classes)
        self.decoder_relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        # Encoder
        x = self.encoder_conv1(x)
        x = self.encoder_bn1(x)
        x = self.encoder_relu1(x)
        x = self.encoder_conv2(x)
        x = self.encoder_bn2(x)
        x = self.encoder_relu2(x)
        x, indices = self.encoder_pool(x)

        # Decoder
        x = self.decoder_unpool(x, indices)
        x = self.decoder_conv1(x)
        x = self.decoder_bn1(x)
        x = self.decoder_relu1(x)
        x = self.decoder_conv2(x)
        x = self.decoder_bn2(x)
        x = self.decoder_relu2(x)

        return x


def build_model(num_classes):
    model = SegNet(num_classes)
    return model


if __name__ == '__main__':
    num_classes = 2  # 背景、住宅、公共设施
    model = build_model(num_classes)
    print(model)