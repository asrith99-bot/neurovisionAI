/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        theme: {
          main: '#141415',
          secondary: '#19191b',
          card: '#1d1d1f',
          elevated: '#252527',
          border: 'rgba(255, 255, 255, 0.07)',
          'border-sage': 'rgba(132, 174, 146, 0.22)',
        },
        sage: {
          primary: '#84ae92',
          secondary: '#557b60',
          soft: '#a3c0aa',
          glow: 'rgba(132, 174, 146, 0.2)',
          dim: 'rgba(132, 174, 146, 0.08)',
        },
        tx: {
          primary: '#ededed',
          secondary: '#b0b0b6',
          muted: '#85858b',
        }
      },
      transitionDuration: {
        DEFAULT: '200ms',
      }
    },
  },
  plugins: [],
}
