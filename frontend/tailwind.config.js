import colors from 'tailwindcss/colors'
import defaultTheme from 'tailwindcss/defaultTheme'

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      screens: {
        wide: '1800px',
      },
      fontFamily: {
        sans: ['"Manrope Variable"', ...defaultTheme.fontFamily.sans],
        mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', ...defaultTheme.fontFamily.mono],
      },
      colors: {
        page: 'var(--bg)',
        card: 'var(--card)',
        soft: 'var(--soft)',
        line: 'var(--line)',
        ink: 'var(--ink)',
        muted: 'var(--muted)',
        accent: 'var(--green)',
        brand: colors.emerald,
        green: colors.emerald,
      },
    },
  },
  plugins: [],
}
