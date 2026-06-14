#!/usr/bin/env python3
import os
import json
import base64
import tempfile
from http.server import SimpleHTTPRequestHandler, HTTPServer
from report_generator import generate_pdf_report

PORT = 8000

class CustomHandler(SimpleHTTPRequestHandler):
    """
    HTTP request handler that serves clinical dashboard static files
    and handles dynamic PDF report generation requests.
    """
    def do_POST(self):
        if self.path == '/api/generate_report':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                # Parse JSON request data
                data = json.loads(post_data.decode('utf-8'))
                
                region = data.get('region', 'Brain Tumor')
                size = data.get('size', '18.5 cm²')
                severity = data.get('severity', 'Moderate')
                recommendation = data.get('recommendation', 'Consult Neurologist for further evaluation.')
                dice = data.get('dice', '96.54%')
                latency = data.get('latency', '180 ms')
                threshold = data.get('threshold', '0.50')
                report_format = data.get('format', 'pdf') # 'pdf' or 'txt'
                
                scan_base64 = data.get('scan_img_base64')
                overlay_base64 = data.get('overlay_img_base64')
                
                scan_tmp_path = None
                overlay_tmp_path = None
                
                # Decode and save the original scan base64 image if provided
                if scan_base64 and ',' in scan_base64:
                    _, encoded = scan_base64.split(',', 1)
                    scan_data = base64.b64decode(encoded)
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as f:
                        f.write(scan_data)
                        scan_tmp_path = f.name
                        
                # Decode and save the overlay base64 image if provided
                if overlay_base64 and ',' in overlay_base64:
                    _, encoded = overlay_base64.split(',', 1)
                    overlay_data = base64.b64decode(encoded)
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as f:
                        f.write(overlay_data)
                        overlay_tmp_path = f.name
                
                # Create a temporary file path for the output PDF
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as f_pdf:
                    pdf_tmp_path = f_pdf.name
                
                # Generate PDF and TXT companion reports
                generate_pdf_report(
                    region=region,
                    size=size,
                    severity=severity,
                    recommendation=recommendation,
                    output_path=pdf_tmp_path,
                    scan_img_path=scan_tmp_path,
                    overlay_img_path=overlay_tmp_path,
                    dice_score=dice,
                    latency=latency,
                    threshold=threshold
                )
                
                txt_tmp_path = pdf_tmp_path.replace('.pdf', '.txt')
                
                # Read content based on format selection
                if report_format == 'txt':
                    with open(txt_tmp_path, 'rb') as txt_file:
                        content_bytes = txt_file.read()
                    content_type = 'text/plain; charset=utf-8'
                    filename = f"medical_report_{region.lower().replace(' ', '_')}.txt"
                else:
                    with open(pdf_tmp_path, 'rb') as pdf_file:
                        content_bytes = pdf_file.read()
                    content_type = 'application/pdf'
                    filename = f"medical_report_{region.lower().replace(' ', '_')}.pdf"
                    
                # Clean up temporary scan/overlay, output PDF, and companion TXT files
                for path in [scan_tmp_path, overlay_tmp_path, pdf_tmp_path, txt_tmp_path]:
                    if path and os.path.exists(path):
                        try:
                            os.remove(path)
                        except OSError as e:
                            print(f"Error removing temp file {path}: {e}")
                        
                # Send successful response header back
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
                self.send_header('Content-Length', str(len(content_bytes)))
                self.end_headers()
                
                # Write file bytes to response stream
                self.wfile.write(content_bytes)
                return
                
            except Exception as e:
                import traceback
                traceback.print_exc()
                
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                error_response = json.dumps({"error": str(e)}).encode('utf-8')
                self.wfile.write(error_response)
                return
                
        # Delegate standard POST paths to SimpleHTTPRequestHandler
        super().do_POST()

def run_server():
    server_address = ('', PORT)
    httpd = HTTPServer(server_address, CustomHandler)
    print(f"MED-QUANT Clinical Dashboard Server running on http://localhost:{PORT}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()

if __name__ == '__main__':
    run_server()
