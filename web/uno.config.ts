import { presetAnthonyDesign } from '@antfu/design/unocss'
import transformerDirectives from '@unocss/transformer-directives'
import { defineConfig, presetIcons, presetWebFonts, presetWind4 } from 'unocss'

export default defineConfig({
  presets: [
    presetAnthonyDesign({
      primary: '#2F8A61',
      darkBackground: '#0E1210',
      overrides: {
        'bg-base': 'bg-[#F8FAF8] dark:bg-[#0E1210]',
        'bg-secondary': 'bg-[#F0F4F1] dark:bg-[#131916]',
      },
    }),
    presetWind4(),
    presetIcons({
      scale: 1.1,
      extraProperties: {
        'display': 'inline-block',
        'vertical-align': 'middle',
      },
    }),
    presetWebFonts({
      provider: 'none',
      fonts: {
        sans: ['DM Sans', 'PingFang SC', 'Noto Sans CJK SC', 'Hiragino Sans GB'],
        mono: ['JetBrains Mono', 'DM Mono', 'Menlo'],
      },
    }),
  ],
  transformers: [transformerDirectives()],
  shortcuts: {
    'z-nav': 'z-[30]',
    'z-dropdown': 'z-[40]',
    'z-tooltip': 'z-[45]',
    'z-toast': 'z-[50]',
    'z-modal-backdrop': 'z-[60]',
    'z-modal-content': 'z-[70]',
    'z-drawer-backdrop': 'z-[80]',
    'z-drawer-content': 'z-[90]',
    'bio-surface': 'bg-raised border border-base rounded-xl',
    'bio-well': 'bg-sunken border border-mute rounded-lg',
    'bio-mono-val': 'font-mono tabular-nums',
  },
})
