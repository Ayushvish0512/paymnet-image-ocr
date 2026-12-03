#!/usr/bin/env python3
import cactus
vision = cactus.Mirage(weights="Model/mirage.cact")
result = vision.describe("WhatsApp Image 2026-10-27 at 5.34.59 PM.jpeg")
print(result)