import argparse
from pathlib import Path

import paho.mqtt.client as mqtt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish all PNG images under outputs/ to MQTT")
    parser.add_argument("--host", default="jetsion.com")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--topic-prefix", default="ntut/HW1")
    parser.add_argument("--qos", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--keepalive", type=int, default=60)
    parser.add_argument("--retain", action="store_true")
    return parser.parse_args()


def collect_images() -> list[Path]:
    return sorted(Path("outputs").rglob("*.png"))


def main() -> None:
    args = parse_args()
    image_paths = collect_images()
    if not image_paths:
        raise RuntimeError("No PNG images found under outputs/")

    client = mqtt.Client(protocol=mqtt.MQTTv311)
    client.connect(args.host, args.port, args.keepalive)
    client.loop_start()

    try:
        for idx, image_path in enumerate(image_paths, start=1):
            topic = f"{args.topic_prefix}/image_{idx:02d}"
            payload = image_path.read_bytes()
            info = client.publish(topic, payload=payload, qos=args.qos, retain=args.retain)
            info.wait_for_publish()
            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                raise RuntimeError(f"Publish failed for {topic}, rc={info.rc}")
            print(f"published: {topic} <- {image_path}")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
