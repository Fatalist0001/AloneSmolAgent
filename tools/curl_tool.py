import subprocess                                                                          
from smolagents import Tool                                                                
                                                                                           
# Ограничение на размер ответа (10KB)                                                      
MAX_RESPONSE_SIZE = 10 * 1024                                                              
                                                                                           
                                                                                           
class CurlTool(Tool):                                                                      
    name = "curl"                                                                          
    description = "Fetch content from the internet using curl. Returns only first 10KB of response."             
                                                                                           
    inputs = {                                                                             
        "url": {"type": "string", "description": "URL to fetch"},                          
        "options": {                                                                       
            "type": "string",                                                              
            "description": "Additional curl options (e.g., -s, -I, -L)",                                      
            "default": "-s",                                                                 
            "nullable": True                                                               
        }                                                                                  
    }                                                                                      
                                                                                           
    output_type = "string"                                                                 
                                                                                           
    def forward(self, url: str, options: str = "-s"):                                        
        # Добавляем --max-time для защиты от зависаний                                     
        command = f"curl --max-time 7 {options} {url}"                                                  
        try:                                                                               
            result = subprocess.check_output(                                              
                command, shell=True, stderr=subprocess.STDOUT, timeout=10                  
            )                                                                              
            decoded = result.decode()                                                      
            # Ограничиваем размер ответа                                                   
            if len(decoded) > MAX_RESPONSE_SIZE:                                           
                return decoded[:MAX_RESPONSE_SIZE] + f"\n\n[TRUNCATED: response was {len(decoded)} bytes, showing only first {MAX_RESPONSE_SIZE} bytes]"
            return decoded                                                                 
        except subprocess.TimeoutExpired:                                                  
            return "Error: Request timed out after 20 seconds"                             
        except subprocess.CalledProcessError as e:                                         
            return e.output.decode()
