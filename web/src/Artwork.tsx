export function Sleeve() {
  return (
    <svg className="sleeve" viewBox="0 0 560 420" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="vinyl" x1="0" y1="0" x2="1" y2=".8">
          <stop stopColor="#151514"/><stop offset=".25" stopColor="#3c3d39"/>
          <stop offset=".42" stopColor="#121312"/><stop offset=".68" stopColor="#1e1e1b"/>
          <stop offset=".83" stopColor="#494946"/><stop offset="1" stopColor="#171715"/>
        </linearGradient>
        <linearGradient id="edge">
          <stop stopColor="#13100c" stopOpacity=".28"/><stop offset=".018" stopColor="#fff" stopOpacity=".22"/>
          <stop offset=".036" stopColor="#fff" stopOpacity="0"/><stop offset=".986" stopColor="#000" stopOpacity="0"/>
          <stop offset="1" stopColor="#17120b" stopOpacity=".26"/>
        </linearGradient>
        <clipPath id="cut"><rect width="323" height="323" rx="2"/></clipPath>
        <filter id="print">
          <feTurbulence type="fractalNoise" baseFrequency=".69" numOctaves="3" stitchTiles="stitch"/>
          <feColorMatrix type="saturate" values="0"/>
        </filter>
      </defs>
      <g transform="translate(31 71) rotate(-9 160 160)">
        <g transform="translate(331 163)" className="record">
          <circle r="158" fill="url(#vinyl)" stroke="#171714" strokeWidth="2"/>
          {Array.from({length: 59}, (_, i) =>
            <circle key={i} r={58 + i * 1.66} stroke={i % 12 === 0 ? '#050504' : '#ccc9c0'}
                    opacity={i % 12 === 0 ? .74 : .28} strokeWidth={i % 12 === 0 ? 1.8 : .45}/>)}
          <path d="M0 0L26 -154A156 156 0 0 1 99 -121Z M0 0L-26 154A156 156 0 0 1 -99 121Z" fill="#fff" opacity=".08"/>
          <circle r="51" fill="#f2542b"/><circle r="45" stroke="#2c251f" strokeWidth=".7"/>
          <circle r="20" fill="#ffe9b6"/>
          <circle r="5" fill="#efece1" stroke="#201e19"/>
          <text x="25" y="5" fontSize="12" fontWeight="800" fill="#191914">A</text>
          <path d="M-12 -27H12M-6 -31H6M-10 28H10M-8 32H8" stroke="#33201b" strokeWidth="2"/>
        </g>
        <g clipPath="url(#cut)" className="jacket">
          <rect width="323" height="323" fill="#f5e9c8"/>
          <rect width="323" height="323" fill="#f15128"/>
          {Array.from({length: 13}, (_, i) =>
            <path key={i} d={`M -12 ${73+i*13} H 58 C 164 ${73+i*13}, 156 ${277-i*13}, 267 ${277-i*13} H335`}
              stroke="#1e211e" strokeWidth="7.2"/>)}
          <circle cx="162" cy="175" r="78" fill="#f7ebcf"/>
          {Array.from({length: 13}, (_, i) =>
            <path key={i} d={`M${100+i*10.4} ${175-68*Math.sqrt(1-((i-6)/6.5)**2)}v${136*Math.sqrt(1-((i-6)/6.5)**2)}`}
                  stroke="#ee4e26" strokeWidth="5"/>)}
          <circle cx="162" cy="175" r="8" fill="#20221c"/>
          <path d="M20 45H303M20 292H303" stroke="#20221c" strokeWidth="1"/>
          <g fill="#20221c" fontFamily="Space Grotesk Variable, sans-serif" fontWeight="700">
            <text x="19" y="35" fontSize="23" letterSpacing="-1">Music Search</text>
            <text x="303" textAnchor="end" y="32" fontSize="10" letterSpacing="1.6">STEREO</text>
            <text x="21" y="309" fontSize="9" letterSpacing="1">SOUND SERIES</text>
            <text x="302" textAnchor="end" y="309" fontSize="9" letterSpacing="1">N° 005</text>
          </g>
          <rect width="323" height="323" fill="url(#edge)"/>
          <rect width="323" height="323" opacity=".27" filter="url(#print)" style={{mixBlendMode:'multiply'}}/>
        </g>
      </g>
    </svg>
  )
}

export function Cover({ index }: { index: number }) {
  const palette = [['#c8d2e7','#2f4e91','#ffefc7'],['#f6bc56','#d84c22','#292620'],
    ['#a9c9aa','#15584f','#f5edc5'],['#e29d9c','#7f3234','#f9deab'],['#b9b8da','#3a3770','#fb986f']]
  const [bg, ink, sun] = palette[index % palette.length]
  return <svg viewBox="0 0 72 72" aria-hidden="true" className="cover" style={{background:bg}}>
    {index % 3 === 1 ? <>
      {Array.from({length:9},(_,i)=><circle key={i} cx="4" cy="68" r={10+i*8} fill="none" stroke={ink} strokeWidth="4"/>)}
      <circle cx="50" cy="21" r="13" fill={sun}/>
    </> : index % 3 === 0 ? <>
      <circle cx="35" cy="31" r="19" fill={sun}/>
      {Array.from({length:9},(_,i)=><path key={i} d={`M-1 ${28+i*5}q20 -10 39 0t38 0`} stroke={ink} strokeWidth="3.6" fill="none"/>)}
    </> : <>
      <circle cx="29" cy="23" r="15" fill={sun}/>
      <path d="M-9 74L37 14 76 74Z" fill={ink}/>
      <path d="M-12 76L17 34 56 76Z" fill={bg}/>
      <path d="M13 76L61 28 82 76Z" fill={sun}/>
    </>}
  </svg>
}
