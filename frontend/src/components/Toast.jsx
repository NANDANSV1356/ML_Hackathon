import React, { useEffect } from "react";
import { CheckCircle2 } from "lucide-react";

export default function Toast({ message, onClose }) {
  useEffect(() => {
    if (!message) return;
    const t = setTimeout(() => onClose?.(), 2600);
    return () => clearTimeout(t);
  }, [message, onClose]);
  if (!message) return null;
  return (
    <div className="eco-toast" role="status" aria-live="polite">
      <CheckCircle2 size={15} /> {message}
    </div>
  );
}
