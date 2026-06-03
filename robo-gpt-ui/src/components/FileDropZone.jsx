import { useDropzone } from "react-dropzone";

/**
 * FileDropZone — drag-and-drop or click-to-upload area.
 * Matches the Rovix dark HMI palette.
 *
 * Props:
 *   onFile(file: File) — called with the first accepted file
 */
export default function FileDropZone({ onFile }) {
    const { getRootProps, getInputProps, isDragActive } = useDropzone({
        accept: {
            "application/pdf": [".pdf"],
            "text/csv": [".csv"],
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
            "text/plain": [".txt"],
            "text/markdown": [".md"],
        },
        multiple: false,
        onDrop: (acceptedFiles) => {
            if (acceptedFiles && acceptedFiles.length > 0) {
                onFile(acceptedFiles[0]);
            }
        },
    });

    return (
        <div
            {...getRootProps()}
            style={{
                border: `1px dashed ${isDragActive ? "#2563EB" : "#30363d"}`,
                borderRadius: 10,
                padding: "12px 16px",
                textAlign: "center",
                cursor: "pointer",
                background: isDragActive
                    ? "rgba(37,99,235,0.07)"
                    : "transparent",
                transition: "border-color 180ms, background 180ms",
                marginTop: 8,
            }}
        >
            <input {...getInputProps()} />
            <span
                style={{
                    fontSize: 12,
                    color: isDragActive ? "#2563EB" : "#484f58",
                    transition: "color 180ms",
                    fontFamily: "var(--font-body)",
                    userSelect: "none",
                }}
            >
                {isDragActive
                    ? "Release to upload…"
                    : "Drop a PDF or CSV here, or click to select"}
            </span>
        </div>
    );
}
