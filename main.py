#!/usr/bin/env python3
"""PID Aquarium - Water Level Controller Simulator."""

from pid_aquarium.app import PIDAquariumApp


def main() -> None:
    app = PIDAquariumApp()
    app.run()


if __name__ == '__main__':
    main()
