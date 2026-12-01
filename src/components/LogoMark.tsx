interface LogoMarkProps {
  size?: number;
  className?: string;
}

export function LogoMark({ size = 26, className = 'shrink-0' }: LogoMarkProps) {
  return (
    <svg
      viewBox="0 0 64 64"
      width={size}
      height={size}
      role="img"
      aria-label="PhishTriage"
      className={className}
    >
      <path
        d="M22 8H11V56H22M42 8H53V56H42"
        fill="none"
        stroke="#E5E9F0"
        strokeWidth="7"
      />
      <circle cx="32" cy="48" r="5.5" fill="#F05252" />
    </svg>
  );
}
