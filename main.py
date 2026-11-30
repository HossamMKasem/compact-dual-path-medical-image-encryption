import argparse

from siita.engine import decrypt_file, encrypt_file, evaluate, keygen, smoke_test, train


def add_keys(parser):
    for index, default in enumerate((1234, 5678, 9012, 3456), start=1):
        parser.add_argument(f"--key{index}", type=int, default=default)


def parser():
    root = argparse.ArgumentParser(description="SIITA adaptive medical image encryption")
    commands = root.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--device", default="auto")

    training = commands.add_parser("train")
    training.add_argument("--data_dir", required=True)
    training.add_argument("--output_dir", default="checkpoints")
    training.add_argument("--epochs", type=int, default=60)
    training.add_argument("--batch_size", type=int, default=2)
    training.add_argument("--image_size", type=int, default=256)
    training.add_argument("--block_size", type=int, default=16)
    training.add_argument("--feature_channels", type=int, default=64)
    training.add_argument("--ratio", type=float, default=0.25)
    training.add_argument("--lr", type=float, default=1e-4)
    training.add_argument("--workers", type=int, default=0)
    training.add_argument("--max_steps", type=int)
    training.add_argument("--max_val_steps", type=int)
    training.add_argument("--device", default="auto")
    add_keys(training)

    evaluation = commands.add_parser(
        "eval", help="v1 (legacy) evaluation; v2 results: rate_distortion_experiment.py, security_statistics_experiment.py")
    evaluation.add_argument("--data_dir", required=True)
    evaluation.add_argument("--ckpt", required=True)
    evaluation.add_argument("--output_dir", default="evaluation")
    evaluation.add_argument("--profiles", default="0.10,0.25,0.50,0.75")
    evaluation.add_argument("--batch_size", type=int, default=1)
    evaluation.add_argument("--workers", type=int, default=0)
    evaluation.add_argument("--max_batches", type=int)
    evaluation.add_argument(
        "--log_every", type=int, default=10,
        help="print evaluation progress every N batches",
    )
    evaluation.add_argument("--device", default="auto")
    add_keys(evaluation)

    key_generation = commands.add_parser("keygen", help="create a random 256-bit key file")
    key_generation.add_argument("--output", default="siita.key")

    encryption = commands.add_parser("encrypt", help="v2 packet: adaptive CS + encrypt-then-MAC")
    encryption.add_argument("--input", required=True)
    encryption.add_argument("--ckpt", required=True)
    encryption.add_argument("--key_file", required=True)
    encryption.add_argument("--output", default="cipher_packet.siita")
    encryption.add_argument("--ratio", type=float, default=0.25)
    encryption.add_argument("--bits", type=int, default=8)
    encryption.add_argument("--coding", choices=("none", "zlib", "lzma"), default="none",
                            help="none = fixed-length packet (length independent of the image)")
    encryption.add_argument("--device", default="auto")

    decryption = commands.add_parser("decrypt", help="verify, decrypt and reconstruct a v2 packet")
    decryption.add_argument("--input", required=True)
    decryption.add_argument("--ckpt", required=True)
    decryption.add_argument("--key_file", required=True)
    decryption.add_argument("--output", default="recovered.png")
    decryption.add_argument("--preliminary", default="preliminary.png")
    decryption.add_argument("--device", default="auto")
    return root


def main():
    args = parser().parse_args()
    if hasattr(args, "key1"):
        args.keys = tuple(getattr(args, f"key{i}") for i in range(1, 5))
    try:
        if args.command == "smoke":
            smoke_test(args.device)
        elif args.command == "train":
            train(args)
        elif args.command == "eval":
            evaluate(args)
        elif args.command == "keygen":
            keygen(args)
        elif args.command == "encrypt":
            encrypt_file(args)
        elif args.command == "decrypt":
            decrypt_file(args)
    except ValueError as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()
