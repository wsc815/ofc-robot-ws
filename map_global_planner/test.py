#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
字体测试脚本 - 检测系统中可用于 Pygame 显示中文的字体
"""

import pygame
import subprocess
import sys

# 初始化 Pygame
pygame.init()

# 窗口设置
WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 600
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("中文字体测试")
clock = pygame.time.Clock()

# 测试文本
TEST_TEXT = "测试中文 Test 123"

def get_font_list():
    """通过 fc-list 获取系统中所有中文字体文件路径"""
    try:
        result = subprocess.run(
            ['fc-list', ':lang=zh', 'file'],
            capture_output=True, text=True, check=True
        )
        font_paths = []
        for line in result.stdout.strip().split('\n'):
            if line and ':' in line:
                path = line.split(':')[0].strip()
                if path not in font_paths:
                    font_paths.append(path)
        return font_paths
    except Exception as e:
        print(f"获取字体列表失败: {e}")
        return []

def test_fonts_with_pygame_font(font_paths):
    """使用 pygame.font.Font 测试字体"""
    successful_fonts = []
    y_offset = 30
    line_height = 35
    font_size = 24

    for path in font_paths:
        try:
            font = pygame.font.Font(path, font_size)
            # 尝试渲染测试文本，如果字体不包含中文字符，会显示空白或方块
            text_surface = font.render(TEST_TEXT, True, (0, 0, 0))
            # 简单的有效性检查：如果渲染出的 surface 宽度太小，说明可能全是空白
            if text_surface.get_width() < 50:  # 粗略阈值
                raise RuntimeError("可能缺少中文字形")
            successful_fonts.append((path, font, text_surface))
            print(f"✅ 可用: {path}")
        except Exception as e:
            print(f"❌ 不可用: {path} - {e}")
            continue

        # 如果已经积累了足够多的字体，可以提前退出（可选）
        # if len(successful_fonts) >= 10: break

    return successful_fonts

def main():
    print("正在扫描系统中的中文字体...")
    font_paths = get_font_list()
    if not font_paths:
        print("未找到任何中文字体，请检查 fontconfig 安装。")
        sys.exit(1)

    print(f"找到 {len(font_paths)} 个中文字体文件，开始测试...")

    # 测试字体
    successful = test_fonts_with_pygame_font(font_paths)

    if not successful:
        print("\n⚠️ 所有字体在 pygame.font 下均失败，尝试使用 pygame.freetype...")
        # 导入 freetype 并测试
        import pygame.freetype
        pygame.freetype.init()
        y_offset = 30
        line_height = 35
        font_size = 24

        for path in font_paths:
            try:
                font = pygame.freetype.Font(path, font_size)
                # 测试渲染
                text_surface, _ = font.render(TEST_TEXT, (0, 0, 0))
                if text_surface.get_width() < 50:
                    raise RuntimeError("可能缺少中文字形")
                successful.append((path, font, text_surface, 'freetype'))
                print(f"✅ freetype 可用: {path}")
            except Exception as e:
                print(f"❌ freetype 不可用: {path} - {e}")
                continue

    if not successful:
        print("\n❌ 没有找到任何可用的中文字体。请安装中文字体包，例如：")
        print("   sudo apt install fonts-noto-cjk")
        sys.exit(1)

    print(f"\n✅ 共找到 {len(successful)} 个可用的字体。正在显示效果...")

    # 绘制字体效果
    screen.fill((255, 255, 255))
    y = 20
    font_size = 24
    for idx, item in enumerate(successful):
        if len(item) == 4:  # freetype 结果
            path, font, text_surface, _ = item
        else:
            path, font, text_surface = item

        # 显示字体文件名（简化）
        font_name = path.split('/')[-1]
        label = f"{idx+1}. {font_name}"
        # 使用系统默认字体绘制标签（以免依赖中文字体）
        sys_font = pygame.font.SysFont(None, 20)
        label_surf = sys_font.render(label, True, (100, 100, 100))
        screen.blit(label_surf, (10, y))

        # 绘制渲染出的中文文本
        screen.blit(text_surface, (10, y + 22))

        y += 60
        if y > WINDOW_HEIGHT - 40:
            # 简单分页处理（这里仅警告）
            print(f"窗口空间不足，仅显示前 {idx+1} 个字体。")
            break

    pygame.display.flip()

    print("\n窗口已打开，查看字体效果。按任意键或关闭窗口退出...")
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                running = False
        clock.tick(30)

    pygame.quit()
    print("测试完成。记录下可用的字体路径，然后在你的代码中使用对应的文件路径。")

if __name__ == "__main__":
    main()